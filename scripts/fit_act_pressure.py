"""Fit one extra sensor load value per learned posture token on the training split."""

import argparse
from pathlib import Path

import numpy as np
import torch

from alexdoor_xas.policies.act.posture import neighborhood, posture_query
from alexdoor_xas.policies.common.training import torch_save_atomic

if __package__:
    from .distill_full_a1 import dataset
else:
    from distill_full_a1 import dataset


@torch.inference_mode()
def fit(args):
    base = torch.load(args.parent, map_location="cuda", weights_only=True)
    if base["format"] != "full-a1-act-v4":
        raise ValueError("Expected the posture ACT")
    sources, x, _, _, src, _, weights = dataset(args.data, base["robot"])
    with np.load(args.forces) as f:
        readings = [f[r["episode"]] for r in sources]
        if any(a.shape != (r["rows"],) for a, r in zip(readings, sources, strict=True)):
            raise ValueError("Load samples must align with entire recordings")
    force = torch.as_tensor(np.concatenate(readings), device="cuda")
    if not force.isfinite().all():
        raise ValueError("Nonfinite load")
    keys = base["state"]["keys"]
    query = posture_query(torch.as_tensor(x, device="cuda"))
    index, attention = map(
        torch.cat, zip(*(neighborhood(b, keys) for b in query.split(1024)), strict=True)
    )
    # A weighted constant least-squares fit at each key. Give whole recordings
    # equal mass, with exactly zero mass on the four reserved recordings.
    rows = np.array([r["rows"] for r in sources])[src]
    mass = torch.as_tensor((weights > 0) / rows, device="cuda", dtype=force.dtype)
    w = attention * mass[:, None]
    total = force.new_zeros(len(keys)).index_add_(0, index.flatten(), w.flatten())
    sums = force.new_zeros(len(keys)).index_add_(0, index.flatten(), (w * force[:, None]).flatten())
    if not (total > 0).all():
        raise ValueError("Unsupported pressure token")
    pressure = (sums / total).clamp_min(0)
    prediction = (attention * pressure[index]).sum(1)
    print(torch.cuda.get_device_name(), len(keys), "keys", int((mass > 0).sum()), "train rows")
    for i, r in enumerate(sources):
        if r["split"] == "validation":
            select = torch.as_tensor(src == i, device="cuda")
            error = (prediction[select] - force[select]).abs()
            print(
                r["episode"], "MAE N", float(error.mean()), "max N", float(prediction[select].max())
            )
    base.update(format="full-a1-act-v5", pressure=pressure)
    torch_save_atomic(args.output, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "data", "forces", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    fit(parser.parse_args())
