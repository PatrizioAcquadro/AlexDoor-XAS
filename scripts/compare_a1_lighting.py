#!/usr/bin/env python
"""Measure the RGB change across two lighting conditions during ordinary inspection."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def compare(dimmer, brighter):
    with h5py.File(dimmer) as left, h5py.File(brighter) as right:
        files = (left, right)
        a, b = (json.loads(f["metadata"].attrs["episode"]) for f in files)
        if any(m["split"] not in ("train", "development") for m in (a, b)):
            raise ValueError("Use training or development recordings")
        if any(a[k] != b[k] for k in ("asset_id", "seed", "inspection", "physics_profile")):
            raise ValueError("Use the same door, reset seed, inspection and physics backend")
        if not 0 < a["lighting_scale"] < b["lighting_scale"]:
            raise ValueError("Supply the lower requested intensity first")
        end = min(m["observation_config"]["static_time_s"] for m in (a, b))
        captures = [f["captures"] for f in files]
        times = [g["time_s"][:] for g in captures]
        shared, dim_rows, bright_rows = np.intersect1d(*times, return_indices=True)
        rows = np.flatnonzero(shared <= end)
        if len(rows) < 2:
            raise ValueError("At least two synchronized inspection frames are required")
        samples = []
        for i in np.unique(rows[[0, len(rows) // 2, -1]]):
            dim_row, bright_row = int(dim_rows[i]), int(bright_rows[i])
            dim, bright = captures
            rgb_delta = bright["rgb"][bright_row].astype(np.int16) - dim["rgb"][dim_row].astype(
                np.int16
            )
            samples.append(
                dict(
                    time_s=float(shared[i]),
                    same_camera_pose=np.array_equal(
                        dim["camera_world"][dim_row], bright["camera_world"][bright_row]
                    ),
                    same_intrinsics=np.array_equal(
                        dim["intrinsics"][dim_row], bright["intrinsics"][bright_row]
                    ),
                    same_depth=np.array_equal(
                        dim["depth_m"][dim_row], bright["depth_m"][bright_row], equal_nan=True
                    ),
                    same_depth_mask=np.array_equal(
                        dim["valid_depth"][dim_row], bright["valid_depth"][bright_row]
                    ),
                    mean_rgb_change_u8=float(rgb_delta.mean()),
                    mean_absolute_rgb_change_u8=float(np.abs(rgb_delta).mean()),
                    changed_pixel_fraction=float(np.any(rgb_delta != 0, axis=-1).mean()),
                )
            )
    return dict(
        episodes=[m["episode_id"] for m in (a, b)],
        requested_scales=[m["lighting_scale"] for m in (a, b)],
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimmer", type=Path)
    parser.add_argument("brighter", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.dimmer, args.brighter), indent=2))
