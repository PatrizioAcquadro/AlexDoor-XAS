"""Train one action-chunk transformer for all stages. Run via torchrun on CUDA."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from alexdoor_xas.dataset.full_a1 import HORIZON
from alexdoor_xas.policies.act.config import ActModelCfg
from alexdoor_xas.policies.act.model import ACTModel, act_loss
from alexdoor_xas.policies.common.training import torch_save_atomic

BATCH = 512
SEED = 9217
UPDATES = 24000
# Extra whole recordings for validation of the live camera features.
GEOMETRY_VALIDATION = {
    "elab5-d1-light095-patch-teacher-01",
    "elab4-d2-plus5-patch-teacher-01",
}


def weights(sources, data, start, geometry):
    """Balance doors and episodes. Only inspection-to-approach earns startup mass."""
    source, stage = data["source"], data["stage"]
    door = np.array([r["door"] for r in sources])[source]
    train = np.array(
        [r["split"] == "train" and r["episode"] not in GEOMETRY_VALIDATION for r in sources]
    )[source]
    full = np.array([r["scope"] in ("cycle", "native_cycle") for r in sources])[source]
    ordinary = np.isin(source, source[start])
    # A kickoff window must be continuous and supervised in its entirety.
    early = np.zeros_like(start)
    for i in np.flatnonzero(start):
        early[i : i + HORIZON] = source[i : i + HORIZON] == source[i]
    w = np.zeros(len(source))
    for d in ("D1", "D2"):
        sel = train & (door == d)

        def add(mask, mass, group=source, sel=sel, d=d):
            rows = mask & sel
            if not rows.any():
                raise ValueError(f"Missing sampling group on {d}")
            ids = group[rows]
            counts = np.bincount(ids)
            w[rows] += mass / (np.count_nonzero(counts) * counts[ids])

        w[sel] += 0.10 / sel.sum()
        add(full, 0.25)
        add(geometry & ordinary, 0.22)
        add(~ordinary, 0.08)
        add(sel, 0.15, stage)
        add(data["crossing"], 0.10)
        add(start, 0.03)
        add(early & ~start, 0.07)
    return w, door


def trajectory_loss(pred, labels, padding, mu, logvar):
    """Train the dispatched row and net chunk displacement alongside masked ACT."""
    loss = act_loss(pred, labels, padding, mu, logvar, kl_weight=1.0)["loss"]
    error = (pred - labels).masked_fill(padding[..., None], 0.0)
    drift = error.sum(1) / (~padding).sum(1, keepdim=True).sqrt()
    return loss + error[:, 0].abs().mean() + 0.25 * drift.abs().mean()


@torch.no_grad()
def validate(model, x, y, pad, validation, scale, groups, starts, approaches):
    model.eval()
    predictions = torch.cat([model.predict(x[j]) for j in validation.split(BATCH)])
    err = (predictions - y[validation]).abs() * scale * 1000
    valid = ~pad[validation]
    values = {}
    for k, rows in groups.items():
        values[k] = err[rows][valid[rows]].mean().item()
    # Each term is expressed in mrad. Include first dispatch and signed bias on
    # complete validation approaches, separately from the long steady regions.
    signed = (predictions[:, 0] - y[validation, 0]) * scale * 1000
    first = err[starts, 0].mean()
    bias = torch.stack([signed[g].mean(0).abs().mean() for g in approaches]).mean()
    stage_mean = float(np.mean(list(values.values())))
    score = stage_mean + float(first) / HORIZON + float(bias)
    model.train()
    return score, dict(
        stage_mean_mrad=stage_mean,
        first_mrad=float(err[:, 0].mean()),
        start_mrad=float(first),
        approach_bias_mrad=float(bias),
        by_stage_mrad=values,
    )


def train(args):
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if (
        not torch.cuda.is_available()
        or BATCH % world
        or world != int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    ):
        raise ValueError("Use a single CUDA node and preserve the global batch")
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    print(
        json.dumps(dict(rank=rank, world=world, gpu=torch.cuda.get_device_name(), batch=BATCH)),
        flush=True,
    )
    manifest = json.loads((args.data / "manifest.json").read_text())
    sources = manifest["sources"]
    with np.load(args.data / "data.npz") as data, np.load(args.context) as context:
        start, extra = context["start"], context["extra"]
        w, doors = weights(sources, data, start, extra[:, -1] > 0)
        x = torch.as_tensor(np.column_stack((data["x"], extra)), device="cuda")
        y, pad = (torch.as_tensor(data[k], device="cuda") for k in ("y", "pad"))
        stage = data["stage"][w == 0]
        starts = torch.as_tensor(start[w == 0], device="cuda")
        vs = data["source"][w == 0]
        approaches = [
            torch.as_tensor((vs == j) & (stage == 0), device="cuda") for j in vs[start[w == 0]]
        ]
        if not rank:
            print(
                json.dumps(
                    dict(
                        train_windows=int((w > 0).sum()),
                        validation_windows=int((w == 0).sum()),
                        train_episodes=len(np.unique(data["source"][w > 0])),
                        genuine_starts=int(start[w > 0].sum()),
                        start_mass=float(w[start].sum() / w.sum()),
                        geometry_mass=float(w[extra[:, -1] > 0].sum() / w.sum()),
                        full_mass=float(
                            w[
                                np.array(
                                    [r["scope"] in ("cycle", "native_cycle") for r in sources]
                                )[data["source"]]
                            ].sum()
                            / w.sum()
                        ),
                    )
                ),
                flush=True,
            )
        groups = {
            f"{d}/{manifest['phases'][s]}": torch.as_tensor(
                (doors[w == 0] == d) & (stage == s), device="cuda"
            )
            for d in ("D1", "D2")
            for s in np.unique(stage)
        }
    validation = torch.as_tensor(np.flatnonzero(w == 0), device="cuda")
    train_rows = torch.as_tensor(np.flatnonzero(w > 0), device="cuda")
    center = x[train_rows].mean(0)
    spread = x[train_rows].std(0).clamp_min(1e-6)
    scale = y[train_rows, 0].std(0).clamp_min(1e-7)
    x = (x - center) / spread
    y = y / scale
    cfg = ActModelCfg(
        chunk_size=HORIZON,
        d_model=128,
        dim_feedforward=384,
        dropout=0.0,
        encoder_layers=1,
        cvae_encoder_layers=1,
        decoder_layers=2,
    )
    model = ACTModel(x.shape[1], 7, cfg).cuda()
    net = DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, UPDATES, eta_min=1e-5)
    # The sampler's stream is identical for every rank, independent of latent sampling.
    torch.manual_seed(SEED + rank)
    cdf = torch.as_tensor(np.cumsum(w) / w.sum(), device="cuda", dtype=torch.float64)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    best = float("inf")
    if not rank:
        args.output.mkdir(parents=True, exist_ok=False)
    steps = 240 if args.benchmark else UPDATES
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(1, steps + 1):
        draws = torch.rand(BATCH, generator=rng, device="cuda", dtype=torch.float64)
        b = torch.searchsorted(cdf, draws, right=True).clamp_max(len(w) - 1).chunk(world)[rank]
        obs, labels, padding = x[b], y[b], pad[b]
        opt.zero_grad(set_to_none=True)
        pred, mu, logvar = net(obs, labels, padding)
        loss = trajectory_loss(pred, labels, padding, mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 40:
            torch.cuda.synchronize()
            timed = time.monotonic()
        if i in (1, 40, steps) or i % 500 == 0:
            torch.cuda.synchronize()
            if not rank:
                elapsed = time.monotonic() - start
                print(
                    json.dumps(
                        dict(
                            step=i,
                            loss=loss.item(),
                            wall_s=elapsed,
                            updates_s=(i - 40) / (time.monotonic() - timed) if i > 40 else None,
                            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        )
                    ),
                    flush=True,
                )
        if i % 1000 == 0 or i == steps:
            if not rank:
                score, metrics = validate(
                    model, x, y, pad, validation, scale, groups, starts, approaches
                )
                print(
                    json.dumps(dict(step=i, selection=score, **metrics)),
                    flush=True,
                )
                if score < best and not args.benchmark:
                    best = score
                    torch_save_atomic(
                        args.output / "best.pt",
                        dict(
                            format="full-a1-act-v2",
                            cfg=asdict(cfg),
                            robot=sources[0]["robot"],
                            state=model.state_dict(),
                            center=center,
                            spread=spread,
                            scale=scale,
                            step=i,
                            selection=score,
                            stage_mean_mrad=metrics["stage_mean_mrad"],
                        ),
                    )
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    train(parser.parse_args())
