"""Fine-tune the single demonstration ACT on separate whole autonomous successes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from alexdoor_xas.dataset.full_a1 import DOORS, HORIZON, LAGS, features, motion_features
from alexdoor_xas.policies.act.config import ActModelCfg
from alexdoor_xas.policies.act.full_a1 import feedback_input
from alexdoor_xas.policies.act.model import ACTModel
from alexdoor_xas.policies.common.training import torch_save_atomic

if __package__:
    from .train_full_a1 import BATCH, SEED, trajectory_loss
else:
    from train_full_a1 import BATCH, SEED, trajectory_loss

# Reserve complete alternate recordings before materializing chunks.
HOLDOUT = {
    "elab2-d1-dim-shared-turn27-01",
    "elab2-d1-nominal-common32-paced-unload-seed6201-01",
    "elab2-d2-nominal-shared-validation-01",
    "elab4-d2-nominal-y-plus5mm-shared-turn27-seed6201-02",
}


def episode(raw):
    q, dq, u, pose = (raw[k].astype(float) for k in ("q", "dq", "target", "pose"))
    first = int(raw["first"])
    rows = np.arange(first, len(q))
    if first < max(LAGS) or len(rows) != len(pose) or len(rows) < HORIZON:
        raise ValueError("Missing observation history or whole cycle")
    x = features(
        q[rows],
        dq[rows],
        u[rows - 1],
        [q[rows - lag] for lag in LAGS],
        np.broadcast_to(raw["depth"], (len(rows), 60)),
    )
    travel = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    extra = motion_features(travel[rows], np.broadcast_to(pose[0, :3], (len(rows), 3)), pose)
    indices = rows[:, None] + np.arange(HORIZON)
    pad = indices >= len(u)
    indices = np.minimum(indices, len(u) - 1)
    y = u[indices] - u[indices - 1]
    y[pad] = 0
    return np.column_stack([x, extra]).astype("f4"), y.astype("f4"), pad


def dataset(folder, robot):
    sources, seen, arrays = [], set(), []
    for path in sorted(folder.glob("*.npz")):
        split = "validation" if path.stem in HOLDOUT else "train"
        with np.load(path) as a:
            if json.loads(str(a["robot"])) != robot:
                raise ValueError("Robot mismatch")
            key = hashlib.sha256(a["target"].tobytes() + a["q"].tobytes()).digest()
            if key in seen:
                raise ValueError(f"Duplicate autonomous source {path}")
            seen.add(key)
            door = DOORS[str(a["asset"])]
            x, y, pad = episode(a)
        i = len(sources)
        sources.append(dict(episode=path.stem, door=door, split=split, rows=len(x)))
        arrays.append((x, y, pad, np.full(len(x), i), np.arange(len(x))))
    if {r["episode"] for r in sources if r["split"] == "validation"} != HOLDOUT:
        raise ValueError("Missing reserved recordings")
    x, y, pad, src, tick = map(np.concatenate, zip(*arrays, strict=True))
    w = np.zeros(len(x))
    for d in ("D1", "D2"):
        ids = [i for i, r in enumerate(sources) if r["door"] == d and r["split"] == "train"]
        for i in ids:
            sel = src == i
            # Every donor gets equal mass. Keep startup identifiable at rest.
            w[sel] = 0.96 / sel.sum()
            w[sel & (tick == 0)] += 0.01
            w[sel & (tick < HORIZON)] += 0.03 / HORIZON
            w[sel] /= 2 * len(ids)
    return sources, x, y, pad, src, tick, w


def disturbed(x, y, pad, offset):
    # Translate encoders and the last receipt together, preserving elastic load.
    # A constant shift of the recent history preserves velocities and differences.
    # Return the perturbed receipt to the same endpoint over the chunk.
    obs = x.clone()
    obs[:, :7] += offset
    labels = y - offset[:, None, :] / HORIZON
    return obs, labels.masked_fill(pad[..., None], 0)


@torch.no_grad()
def validate(model, inputs, x, y, pad, indices, scale):
    model.eval()
    # Fixed feedback probes use the logged external observations. Reintegrate the
    # predicted receipts to expose accumulated drift. This is not a physics score.
    a = indices
    offset = torch.zeros_like(x[a, :7])
    checkpoints = []
    for t in range(48):
        obs = x[a + t].clone()
        obs[:, :7] += offset
        pred = model.predict(inputs(obs))[:, 0] * scale
        offset += pred - y[a + t, 0]
        if t in (0, 11, 47):
            checkpoints.append(offset.abs().mean().item() * 1000)
    model.train()
    return checkpoints


def train(args):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    print("CUDA", torch.cuda.get_device_name(), flush=True)
    base = torch.load(args.parent, map_location="cuda", weights_only=True)
    if base["format"] != "full-a1-act-v2":
        raise ValueError("Expected the geometry ACT parent")
    sources, x, y, pad, src, tick, w = dataset(args.data, base["robot"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Train and held-out rows", int((w > 0).sum()), int((w == 0).sum()), flush=True)
    held = []
    for i, r in enumerate(sources):
        if r["split"] == "validation":
            rows = np.flatnonzero(src == i)
            held.extend(rows[np.linspace(0, len(rows) - 48, 96, dtype=int)])
    held = torch.tensor(held, device="cuda")
    x, y, pad = (torch.as_tensor(a, device="cuda") for a in (x, y, pad))
    cdf = torch.tensor(np.cumsum(w) / w.sum(), device="cuda")
    center, spread, scale = (base[k] for k in ("center", "spread", "scale"))

    def inputs(obs):
        return feedback_input(obs, center, spread)

    cfg = ActModelCfg(**base["cfg"])
    width = inputs(x[:1]).shape[1]
    model = ACTModel(width, 7, cfg).cuda()
    state = base["state"]
    state["obs_proj.weight"] = torch.nn.functional.pad(
        state["obs_proj.weight"], (0, width - len(center))
    )
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=3e-6)
    best = float("inf")
    start = time.monotonic()
    for step in range(1, args.updates + 1):
        b = torch.searchsorted(
            cdf, torch.rand(BATCH, device="cuda", dtype=torch.float64), right=True
        )
        choice = torch.rand(BATCH, 1, device="cuda")
        sigma = (choice > 0.25) * 0.002 + (choice > 0.8) * 0.006
        offset = sigma * torch.randn(BATCH, 7, device="cuda")
        obs, labels = disturbed(x[b], y[b], pad[b], offset)
        labels = labels / scale
        opt.zero_grad(set_to_none=True)
        pred, mu, logvar = model(inputs(obs), labels, pad[b])
        loss = trajectory_loss(pred, labels, pad[b], mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, 100) or step % 1000 == 0 or step == args.updates:
            print(
                "step",
                step,
                "loss",
                loss.item(),
                "elapsed",
                round(time.monotonic() - start, 2),
                "peak MiB",
                torch.cuda.max_memory_allocated() / 2**20,
                flush=True,
            )
        if step % 2000 == 0 or step == args.updates:
            errors = validate(model, inputs, x, y, pad, held, scale)
            score = errors[-1]
            print("receipt drift mrad at 1, 12, 48 ticks", errors, flush=True)
            if score < best:
                best = score
                torch_save_atomic(
                    args.output / "best.pt",
                    dict(
                        format="full-a1-act-v3",
                        cfg=base["cfg"],
                        robot=base["robot"],
                        state=model.state_dict(),
                        center=center,
                        spread=spread,
                        scale=scale,
                        step=step,
                        selection=score,
                    ),
                )
                print("selected", step, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--updates", type=int, default=32000)
    train(cli.parse_args())
