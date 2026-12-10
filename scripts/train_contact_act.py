"""Fine-tune the single ACT motor with the live sensors measured in whole donor runs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from alexdoor_xas.dataset.full_a1 import HORIZON
from alexdoor_xas.policies.act.config import ActModelCfg
from alexdoor_xas.policies.act.posture import (
    PostureACT,
    contact_features,
    denoise_patch,
    posture_query,
)
from alexdoor_xas.policies.common.training import torch_save_atomic

if __package__:
    from .distill_full_a1 import dataset
    from .train_full_a1 import BATCH, SEED, trajectory_loss
else:
    from distill_full_a1 import dataset
    from train_full_a1 import BATCH, SEED, trajectory_loss


DISPATCH = 3


def episode_mass(force):
    """Sample true starts and both edges of sustained load in addition to whole episodes."""
    n = len(force)
    loaded = np.convolve((force >= 0.1).astype(int), np.ones(30, int), mode="valid") == 30
    onset = np.flatnonzero(loaded)
    if not len(onset):
        raise ValueError("No sustained donor contact")
    weights = np.full(n, 0.70 / n)
    weights[0] += 0.03
    weights[:HORIZON] += 0.07 / HORIZON
    for i in (onset[0], onset[-1] + 29):
        # Center one second on either side. These weights never enter the actor.
        window = np.arange(max(0, i - 60), min(n, i + 61))
        weights[window] += 0.10 / len(window)
    return weights


@torch.inference_mode()
def validation_error(model, query, y, held, scale):
    """Reintegrate dispatched chunks from receipts using the held sensor stream."""
    model.eval()
    ack = query[held, :7]
    diffs = []
    for i in range(0, 120, DISPATCH):
        state = torch.cat((ack, query[held + i, 7:]), 1)
        pred = model.increments(state, scale)[:, :DISPATCH]
        delivered = ack[:, None] + pred.cumsum(1)
        expected = query[held + i, None, :7] + y[held + i, :DISPATCH].cumsum(1)
        diffs.append((delivered - expected).abs().mean())
        ack = delivered[:, -1]
    model.train()
    return float(torch.stack(diffs).mean() * 1000)


def train(args):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    print("CUDA", torch.cuda.get_device_name(), flush=True)
    base = torch.load(args.parent, map_location="cuda", weights_only=True)
    if base["format"] != "full-a1-act-v6":
        raise ValueError("Expected the complete revision 6 ACT")
    sources, x, y, pad, src, tick, w = dataset(args.data, base["robot"])
    with np.load(args.forces) as saved:
        fs = []
        for i, r in enumerate(sources):
            select = src == i
            f = saved[r["episode"]].copy()
            if f.shape != (r["rows"],) or not np.isfinite(f).all():
                raise ValueError("Bad donor load stream")
            f[0] = 0.0
            fs.append(f)
            if r["split"] == "train":
                w[select] = w[select].sum() * episode_mass(f)
    x, y, pad, force, mass = (
        torch.as_tensor(a, device="cuda") for a in (x, y, pad, np.concatenate(fs), w)
    )
    query = posture_query(x)
    for i in range(len(sources)):
        rows = np.flatnonzero(src == i)
        query[rows, 7:10] = 0.3 * denoise_patch(x[rows[0], 110:113], **base["patch_prior"])
    live = contact_features(x, force)
    fit = live[mass > 0]
    mean, std = fit.mean(0), fit.std(0).clamp_min(1e-5)
    query = torch.cat((query, ((live - mean) / std).clamp(-6, 6)), -1)
    held = torch.tensor(
        np.concatenate(
            [
                np.flatnonzero(src == i)[:-119:48]
                for i, r in enumerate(sources)
                if r["split"] == "validation"
            ]
        ),
        device="cuda",
    )
    print(
        "train rows",
        len(fit),
        "held segments",
        len(held),
        "starts",
        int(((w > 0) & (tick == 0)).sum()),
        flush=True,
    )
    cfg = ActModelCfg(**base["cfg"])
    state = base["state"]
    model = PostureACT(state["keys"], cfg, len(mean)).cuda()
    state["obs_proj.weight"] = torch.nn.functional.pad(state["obs_proj.weight"], (0, len(mean)))
    model.load_state_dict(state)
    cdf = mass.cumsum(0) / mass.sum()
    scale = base["scale"]
    opt = torch.optim.AdamW(model.parameters(), lr=7e-5, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=3e-6)
    best = float("inf")
    for step in range(1, args.updates + 1):
        rows = torch.searchsorted(
            cdf, torch.rand(BATCH, device="cuda", dtype=mass.dtype), right=True
        )
        obs = query[rows]
        jitter = torch.randn_like(obs[:, :7]) * torch.rand_like(obs[:, :1]) * 0.003
        obs[:, :7] += jitter
        labels = (y[rows] - jitter[:, None] / HORIZON).masked_fill(pad[rows, :, None], 0)
        opt.zero_grad(set_to_none=True)
        pred, mu, logvar = model.train_chunk(obs, labels, pad[rows], scale)
        loss = trajectory_loss(pred, labels / scale, pad[rows], mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 1000 == 0:
            print("step", step, "loss", float(loss.detach()), flush=True)
        if step % 2000 == 0 or step == args.updates:
            error = validation_error(model, query, y, held, scale)
            print("held feedback replay mrad", step, error, flush=True)
            if error < best:
                best = error
                torch_save_atomic(
                    args.output,
                    dict(
                        format="full-a1-act-v7",
                        state=model.state_dict(),
                        cfg=base["cfg"],
                        robot=base["robot"],
                        scale=scale,
                        patch_prior=base["patch_prior"],
                        live=dict(mean=mean, std=std, dispatch_rows=DISPATCH),
                        step=step,
                        selection=best,
                    ),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "parent", "forces", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--updates", type=int, default=10000)
    train(cli.parse_args())
