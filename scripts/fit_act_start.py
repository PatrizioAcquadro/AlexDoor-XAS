"""Fit the initial patch prior from one real inspection per training recording."""

import argparse
from pathlib import Path

import numpy as np
import torch

from alexdoor_xas.policies.common.training import torch_save_atomic

if __package__:
    from .distill_full_a1 import dataset
else:
    from distill_full_a1 import dataset


def patch_bandwidth(depth, patch):
    """Pool patch dispersion only between repeats with identical inspection depth."""
    _, group = np.unique(depth, axis=0, return_inverse=True)
    scatter = np.zeros((3, 3))
    count = 0
    for i in np.unique(group):
        points = patch[group == i]
        centered = points - points.mean(0)
        scatter += centered.T @ centered
        count += len(points) - 1
    if count == 0 or not scatter.any():
        raise ValueError("Cannot estimate patch variation from repeated inspections")
    return np.sqrt(np.linalg.eigvalsh(scatter / count)[-1])


@torch.inference_mode()
def fit(args):
    base = torch.load(args.parent, map_location="cuda", weights_only=True)
    if base["format"] != "full-a1-act-v5":
        raise ValueError("Expected a pressure ACT")
    sources, x, _, _, src, tick, _ = dataset(args.data, base["robot"])
    rows = (tick == 0) & np.array([r["split"] == "train" for r in sources])[src]
    patch = x[rows, 110:113]
    bandwidth = patch_bandwidth(x[rows, 49:109], patch)
    base.update(
        format="full-a1-act-v6",
        patch_prior=dict(
            examples=torch.as_tensor(patch, device="cuda"),
            bandwidth=torch.tensor(bandwidth, dtype=torch.float32, device="cuda"),
        ),
    )
    torch_save_atomic(args.output, base)
    print(torch.cuda.get_device_name(), len(patch), "training starts, bandwidth m", bandwidth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    fit(parser.parse_args())
