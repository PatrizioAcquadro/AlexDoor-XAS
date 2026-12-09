"""Join synchronized observed features and genuine episode starts to the audited rows."""

import argparse
import json
from pathlib import Path

import numpy as np

from alexdoor_xas.dataset.full_a1 import motion_features, windows
from alexdoor_xas.recording.b1 import PHASES


def context(data, samples):
    rows = windows(data["mask"])
    q, stage = data["q"].astype(float), data["stage"]
    travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    first = rows[0]
    start = np.zeros(len(rows), bool)
    start[0] = (
        first > 0
        and stage[first] == PHASES.index("approach")
        and np.all(stage[:first] == PHASES.index("inspect"))
    )
    initial = np.zeros(3)
    current = np.zeros((len(rows), 9))
    if len(samples):
        ticks = samples[:, 0].astype(int)
        if not np.isfinite(samples).all() or not (np.diff(ticks) > 0).all() or ticks[0] > first:
            raise ValueError("Invalid sensor sequence")
        idx = np.searchsorted(ticks, rows)
        if np.any(idx >= len(ticks)) or not np.array_equal(ticks[idx], rows):
            raise ValueError("Missing measured geometry within a supervised interval")
        current = samples[idx, 1:]
        initial = samples[0, 1:4]
    extra = motion_features(travel[rows], np.broadcast_to(initial, (len(rows), 3)), current)
    return extra.astype("f4"), start


def build(dataset, geometry, output):
    sources = json.loads((dataset / "manifest.json").read_text())["sources"]
    with np.load(dataset / "data.npz") as data:
        previous, stage = data["source"], data["stage"]
    observed = {}
    for path in geometry:
        with np.load(path) as records:
            for name in records:
                if name in observed:
                    raise ValueError(f"Duplicate geometry {name}")
                observed[name] = records[name]
    features, starts = [], []
    offset = 0
    for i, r in enumerate(sources):
        samples = (
            observed.get(r["episode"], [])
            if r["scope"].startswith("native")
            else observed[r["episode"]]
        )
        with np.load(r["file"]) as raw:
            x, first = context(raw, samples)
            sl = slice(offset, offset + len(x))
            if not (previous[sl] == i).all() or not np.array_equal(
                stage[sl], raw["stage"][windows(raw["mask"])]
            ):
                raise ValueError("Context does not match the audited windows")
        features.append(x)
        starts.append(first)
        offset += len(x)
    if offset != len(previous):
        raise ValueError("Missing windows")
    np.savez_compressed(output, extra=np.concatenate(features), start=np.concatenate(starts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("geometry", type=Path, nargs="+")
    args = cli.parse_args()
    build(args.dataset, args.geometry, args.output)
