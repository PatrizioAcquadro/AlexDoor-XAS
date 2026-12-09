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
UPDATES = 12000


def weights(sources, data):
    """Half uniform within each door, plus stage and transition coverage."""
    source = data["source"]
    stage, crossing = data["stage"], data["crossing"]
    door = np.array([r["door"] for r in sources])[source]
    train = np.array([r["split"] == "train" for r in sources])[source]
    w = np.zeros(len(source))
    for d in ("D1", "D2"):
        sel = train & (door == d)
        w[sel] += 0.5 / sel.sum()
        for s in np.unique(stage[sel]):
            rows = sel & (stage == s)
            w[rows] += 0.4 / (len(np.unique(stage[sel])) * rows.sum())
        transitions = sel & crossing
        w[transitions] += 0.1 / transitions.sum()
    return w, door


@torch.no_grad()
def validate(model, x, y, pad, validation, scale, groups):
    model.eval()
    predictions = torch.cat([model.predict(x[j]) for j in validation.split(BATCH)])
    err = (predictions - y[validation]).abs() * scale * 1000
    valid = ~pad[validation]
    values = {}
    for k, rows in groups.items():
        values[k] = err[rows][valid[rows]].mean().item()
    model.train()
    return float(np.mean(list(values.values()))), values, float(err[:, 0].mean())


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
    with np.load(args.data / "data.npz") as data:
        w, doors = weights(sources, data)
        x, y, pad = (torch.as_tensor(data[k], device="cuda") for k in ("x", "y", "pad"))
        stage = data["stage"][w == 0]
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
        loss = act_loss(pred, labels, padding, mu, logvar, kl_weight=1.0)["loss"]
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
                score, metrics, first = validate(model, x, y, pad, validation, scale, groups)
                print(
                    json.dumps(
                        dict(step=i, stage_mean_mrad=score, first_mrad=first, by_stage_mrad=metrics)
                    ),
                    flush=True,
                )
                if score < best and not args.benchmark:
                    best = score
                    torch_save_atomic(
                        args.output / "best.pt",
                        dict(
                            format="full-a1-act-v1",
                            cfg=asdict(cfg),
                            robot=sources[0]["robot"],
                            state=model.state_dict(),
                            center=center,
                            spread=spread,
                            scale=scale,
                            step=i,
                            stage_mean_mrad=score,
                        ),
                    )
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    train(parser.parse_args())
