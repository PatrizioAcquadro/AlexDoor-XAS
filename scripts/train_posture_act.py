"""Fit one ACT in a local joint reference frame using whole autonomous donor runs."""

import argparse
import json
import time
from pathlib import Path

import torch

from alexdoor_xas.policies.act.config import ActModelCfg
from alexdoor_xas.policies.act.posture import PostureACT, posture_query
from alexdoor_xas.policies.common.training import torch_save_atomic

if __package__:
    from .distill_full_a1 import dataset
    from .train_full_a1 import BATCH, SEED, trajectory_loss
else:
    from distill_full_a1 import dataset
    from train_full_a1 import BATCH, SEED, trajectory_loss


@torch.no_grad()
def cluster(x, count):
    """Lloyd centroids over unordered training observations, without action labels."""
    keys = x[torch.randperm(len(x), device=x.device)[:count]]
    for _ in range(8):
        labels = torch.cat(
            [
                torch.cdist(b, keys, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                for b in x.split(1024)
            ]
        )
        n = torch.bincount(labels, minlength=len(keys))
        total = torch.zeros_like(keys).index_add_(0, labels, x)
        keys = total[n > 0] / n[n > 0, None]
    return keys


@torch.no_grad()
def validate(model, query, y, starts, scale):
    # Recompute every receipt from the student's last dispatch. Only the
    # recorded camera normal and the initial observation remain exogenous.
    model.eval()
    ack = query[starts, :7]
    error = torch.zeros_like(ack)
    for i in range(120):
        state = torch.cat((ack, query[starts + i, 7:]), dim=1)
        delta = model.increments(state, scale)[:, 0]
        ack = ack + delta
        error += (ack - query[starts + i, :7] - y[starts + i, 0]).abs()
    model.train()
    return float(error.mean() * 1000 / 120)


def train(args):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    print("CUDA", torch.cuda.get_device_name(), flush=True)
    base = torch.load(args.parent, map_location="cuda", weights_only=True)
    if base["format"] != "full-a1-act-v3":
        raise ValueError("Expected the distilled ACT")
    sources, x, y, pad, src, tick, w = dataset(args.data, base["robot"])
    args.output.mkdir(exist_ok=False)
    (args.output / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    x, y, pad, src, tick, w = (torch.as_tensor(a, device="cuda") for a in (x, y, pad, src, tick, w))
    query = posture_query(x)
    scale = base["scale"]
    held = torch.cat(
        [
            torch.where(src == i)[0][:-119:48]
            for i, r in enumerate(sources)
            if r["split"] == "validation"
        ]
    )
    keys = cluster(query[w > 0], 12288)
    print(
        "keys",
        keys.shape,
        "train",
        int((w > 0).sum()),
        "validation segments",
        len(held),
        flush=True,
    )
    model = PostureACT(keys, ActModelCfg(**base["cfg"])).cuda()
    state = base["state"]
    del state["obs_proj.weight"], state["obs_proj.bias"]
    missing, extra = model.load_state_dict(state, strict=False)
    assert (
        set(missing) == {"keys", "tokens.weight", "obs_proj.weight", "obs_proj.bias"} and not extra
    )
    opt = torch.optim.AdamW(
        [
            {"params": model.tokens.parameters(), "lr": 0.002},
            {
                "params": [p for k, p in model.named_parameters() if not k.startswith("tokens.")],
                "lr": 0.0002,
            },
        ],
        fused=True,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=2e-6)
    cdf = w.cumsum(0) / w.sum()
    start = time.monotonic()
    best = float("inf")
    for step in range(1, args.updates + 1):
        b = torch.searchsorted(
            cdf, torch.rand(BATCH, device="cuda", dtype=torch.float64), right=True
        )
        obs = query[b]
        # Perturb the previous command. Spread the compensating displacement
        # across the chunk while leaving the real sensor geometry unchanged.
        noise = torch.randn_like(obs[:, :7]) * torch.rand_like(obs[:, :1]) * 0.003
        obs[:, :7] += noise
        labels = (y[b] - noise[:, None] / model.cfg.chunk_size).masked_fill(pad[b, :, None], 0)
        opt.zero_grad(set_to_none=True)
        pred, mu, logvar = model.train_chunk(obs, labels, pad[b], scale)
        loss = trajectory_loss(pred, labels / scale, pad[b], mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, 100) or step % 1000 == 0:
            print(
                step,
                "loss",
                float(loss.detach()),
                "wall",
                round(time.monotonic() - start, 2),
                "peak MiB",
                torch.cuda.max_memory_allocated() / 2**20,
                flush=True,
            )
        if step % 3000 == 0 or step == args.updates:
            score = validate(model, query, y, held, scale)
            print(step, "120-tick mean command error mrad", score, flush=True)
            result = dict(
                format="full-a1-act-v4",
                state=model.state_dict(),
                scale=scale,
                cfg=base["cfg"],
                robot=base["robot"],
                step=step,
                selection=score,
            )
            if score < best:
                best = score
                torch_save_atomic(args.output / "best.pt", result)
            if step == args.updates:
                torch_save_atomic(args.output / "last.pt", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--updates", type=int, default=24000)
    train(cli.parse_args())
