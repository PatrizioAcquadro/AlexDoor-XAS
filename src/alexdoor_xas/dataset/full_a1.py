"""Causal measurements and A1 targets for the single-policy experiment."""

import hashlib
import json

import numpy as np

DT = 1 / 60
HORIZON = 12
LAGS = (6, 30, 120, 240)
DOORS = {"animated-door-1-88abf40": "D1", "door-2738468b94d74c5f": "D2"}


def inspection_depth(depth, valid):
    """Metric head depth at the end of the common scan, pooled over valid pixels."""
    depth, valid = np.asarray(depth), np.asarray(valid, bool)
    if depth.shape != (600, 960, 1) or valid.shape != depth.shape or not valid.any():
        raise ValueError("Missing calibrated inspection depth")

    def blocks(x):
        return x.reshape(6, 100, 10, 96).sum(axis=(1, 3), dtype=float).ravel()

    count = blocks(valid)
    return blocks(np.where(valid, np.minimum(depth, 5), 0)) / np.maximum(count, 1)


def features(q, dq, previous, history, depth):
    """Shared deployment and dataset map. History contains measured arm positions only."""
    return np.concatenate([q, dq, previous - q, *(q - old for old in history), depth], axis=-1)


def windows(mask, horizon=HORIZON):
    """Only a true recording end may be padded. Stage transitions are real actions."""
    real = np.asarray(mask, bool)
    padded = np.pad(real, (0, horizon - 1), constant_values=True)
    return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(padded, horizon).all(-1))


def motion_features(travel, initial, current):
    """Encoder path length and measured panel geometry, with explicit missingness."""
    offset, normal, axis = np.split(np.asarray(current), 3, axis=-1)
    return np.concatenate(
        [
            np.log1p(np.asarray(travel)[..., None] / 0.005),
            initial,
            offset,
            normal,
            normal - axis,
            np.linalg.norm(normal, axis=-1, keepdims=True) > 0.5,
        ],
        axis=-1,
    )


def sensor_geometry(path):
    """Read synchronized contact poses, rejecting conflicting samples at one tick."""
    samples = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            d = row.get("decision") or {}
            if "patch_from_tool_m" not in d:
                continue
            t = row["time_s"]
            tick = round(t * 60)
            value = d["patch_from_tool_m"] + d["observed_normal"] + d["tool_axis"]
            if abs(t - tick / 60) > 1e-8 or samples.setdefault(tick, value) != value:
                raise ValueError(f"Conflicting sensor time or pose {path} {t}")
    return np.asarray([[i, *v] for i, v in samples.items()], dtype=np.float64).reshape(-1, 10)


# Reserve complete alternate recordings before materializing chunks.
DISTILLATION_HOLDOUT = {
    "elab2-d1-dim-shared-turn27-01",
    "elab2-d1-nominal-common32-paced-unload-seed6201-01",
    "elab2-d2-nominal-shared-validation-01",
    "elab4-d2-nominal-y-plus5mm-shared-turn27-seed6201-02",
}


def distillation_episode(raw):
    """Build causal features and padded action chunks for a complete donor."""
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


def load_distillation_data(folder, robot):
    """Check split membership and donor uniqueness before balancing by door."""
    sources, seen, arrays = [], set(), []
    for path in sorted(folder.glob("*.npz")):
        split = "validation" if path.stem in DISTILLATION_HOLDOUT else "train"
        with np.load(path) as a:
            if json.loads(str(a["robot"])) != robot:
                raise ValueError("Robot mismatch")
            key = hashlib.sha256(a["target"].tobytes() + a["q"].tobytes()).digest()
            if key in seen:
                raise ValueError(f"Duplicate autonomous source {path}")
            seen.add(key)
            door = DOORS[str(a["asset"])]
            x, y, pad = distillation_episode(a)
        i = len(sources)
        sources.append(dict(episode=path.stem, door=door, split=split, rows=len(x)))
        arrays.append((x, y, pad, np.full(len(x), i), np.arange(len(x))))
    if {r["episode"] for r in sources if r["split"] == "validation"} != DISTILLATION_HOLDOUT:
        raise ValueError("Missing reserved recordings")
    x, y, pad, src, tick = map(np.concatenate, zip(*arrays, strict=True))
    w = np.zeros(len(x))
    for d in ("D1", "D2"):
        ids = [i for i, r in enumerate(sources) if r["door"] == d and r["split"] == "train"]
        if not ids:
            raise ValueError(f"Missing training donors for {d}")
        for i in ids:
            sel = src == i
            # Every donor gets equal mass. Keep startup identifiable at rest.
            w[sel] = 0.96 / sel.sum()
            w[sel & (tick == 0)] += 0.01
            w[sel & (tick < HORIZON)] += 0.03 / HORIZON
            w[sel] /= 2 * len(ids)
    return sources, x, y, pad, src, tick, w
