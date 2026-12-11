"""Deduplicate source recordings and split before building full-task ACT chunks."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexdoor_xas.dataset.full_a1 import DOORS, HORIZON, LAGS, features, windows  # noqa: E402
from alexdoor_xas.recording.b1 import PHASES  # noqa: E402

# Hold out whole visual variants and recent teacher examples from the training doors.
VALIDATION = {
    "act-a1-complete-cycle-20261026-D1-V",
    "act-a1-complete-cycle-20261026-D2-V",
    "elab2-d2-minus5mm-nominal-teacher40-01",
    "elab3-d1-bright-teacher-01",
    "elab2-d1-dim-paced30-teacher22-seed6201-01",
}


def unique_sources(audits):
    corpus = json.loads((ROOT / "datasets/doors/b1/corpus.json").read_text())
    train = {d["asset_id"] for d in corpus["doors"] if d["split"] == "train"}
    selected, aliases, excluded, seen = {}, {}, [], {}
    for audit in audits:
        with audit.open() as file:
            for r in map(json.loads, file):
                if "excluded" in r:
                    excluded.append(r)
                    continue
                name = r["episode"]
                if r["asset"] not in train or DOORS[r["asset"]] != r["door"]:
                    raise ValueError("Non-training asset")
                path = audit.parent / r["file"]
                with np.load(path) as a:
                    # A mirrored run or renamed copy must never cross the recording split.
                    digest = hashlib.sha256()
                    for k in ("q", "dq", "target", "depth"):
                        digest.update(a[k].tobytes())
                    key = digest.digest()
                if name in seen and seen[name] != key:
                    raise ValueError(f"Conflicting recording {name}")
                seen[name] = key
                reserved = any(
                    label and label.split(":", 1)[0] in VALIDATION for label in (name, r["parent"])
                )
                if key in aliases:
                    original = aliases[key]
                    if selected[original]["asset"] != r["asset"]:
                        raise ValueError(f"Conflicting doors for recording {name}")
                    with np.load(selected[original]["file"]) as first, np.load(path) as other:
                        for k in ("mask", "stage"):
                            np.testing.assert_array_equal(first[k], other[k])
                    selected[original]["copies"].append([name, str(path)])
                    # A reserved name or parent on any copy protects the whole trajectory.
                    if reserved:
                        selected[original]["split"] = "validation"
                    continue
                aliases[key] = name
                selected[name] = dict(
                    r, file=str(path), copies=[], split="validation" if reserved else "train"
                )
    if len({json.dumps(r["robot"], sort_keys=True) for r in selected.values()}) != 1:
        raise ValueError("Robot asset mismatch")
    return selected, excluded


def samples(data):
    q, dq, target, delta, mask, stage = (
        data[k] for k in ("q", "dq", "target", "delta", "mask", "stage")
    )
    rows = windows(mask)
    if not len(rows) or rows[0] == 0:
        raise ValueError("No supported window with an acknowledged target")
    indices = rows[:, None] + np.arange(HORIZON)
    pad = indices >= len(q)
    indices = np.minimum(indices, len(q) - 1)
    if not mask[indices].all() or not np.allclose(delta, target - q, atol=1e-9, rtol=0):
        raise ValueError("Invalid applied actions")
    history = [q[np.maximum(0, rows - lag)] for lag in LAGS]
    x = features(
        q[rows],
        dq[rows],
        target[rows - 1],
        history,
        np.broadcast_to(data["depth"], (len(rows), 60)),
    )
    # Factor out only the tracking deflection, separately at each label's own tick.
    increments = delta[indices] - (target[indices - 1] - q[indices])
    increments[pad] = 0
    change = stage[indices] != stage[rows, None]
    return rows, x.astype("f4"), increments.astype("f4"), pad, stage[rows], change.any(1)


def index(audits, output, cluster):
    selected, excluded = unique_sources(audits)
    arrays, prior = [], {} if cluster is None else json.loads(cluster.read_text())
    missing = (
        set(prior) - set(selected) - {alias for r in selected.values() for alias, _ in r["copies"]}
    )
    if missing:
        raise ValueError(f"Missing previously admitted sources: {sorted(missing)}")
    for i, (name, r) in enumerate(selected.items()):
        with np.load(r["file"]) as d:
            rows, x, y, pad, stage, edge = samples(d)
            for review in (
                v
                for key in {name, *(a for a, _ in r["copies"])}
                for v in prior.get(key, {}).values()
            ):
                if not np.isin(review["rows"], rows).all():
                    raise ValueError(f"Missing reviewed windows for {name}")
            r["windows"] = np.bincount(stage, minlength=len(PHASES)).tolist()
            r["crossings"] = dict(
                Counter(
                    f"{PHASES[a]}-{PHASES[b]}"
                    for a, b in zip(
                        stage[edge],
                        d["stage"][np.minimum(len(d["stage"]) - 1, rows[edge] + HORIZON - 1)],
                        strict=True,
                    )
                )
            )
            arrays.append((x, y, pad, stage, edge, np.full(len(rows), i)))
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        phases=PHASES,
        cluster_sources=len(prior),
        sources=list(selected.values()),
        excluded=excluded,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    np.savez(
        output / "data.npz",
        **dict(
            zip(
                ("x", "y", "pad", "stage", "crossing", "source"),
                map(np.concatenate, zip(*arrays, strict=True)),
                strict=True,
            )
        ),
    )
    for split in ("train", "validation"):
        for door in ("D1", "D2"):
            group = [r for r in selected.values() if r["split"] == split and r["door"] == door]
            print(split, door, Counter(r["scope"] for r in group))
            for k in ("recorded", "eligible", "windows"):
                print(k, np.sum([r[k] for r in group], axis=0))
            print(sum((Counter(r["crossings"]) for r in group), Counter()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audits", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cluster", type=Path)
    args = parser.parse_args()
    index(args.audits, args.output, args.cluster)
