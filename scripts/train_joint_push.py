"""Fit a local joint velocity policy on reviewed sensor-teacher pushes."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.joint_push import predict_velocity, push_features
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.sensor_a1 import review_demonstration


def examples(path, *, dynamic=False):
    report = json.loads((path / "report.json").read_text())
    complete = report["runner"]["reason"] == "observed_task_complete"
    meta, mask = review_demonstration(path, allow_corrections=complete, push_only=not complete)
    if meta["split"] != "train":
        raise ValueError("Expected train-split teacher supervision")
    contact = {}
    with (path / "operational-contact.jsonl").open() as stream:
        for r in map(json.loads, stream):
            normal = (r.get("decision") or {}).get("observed_normal")
            if r["status"] == "contact" and normal is not None:
                observed = [*normal, r["normal_force_lower_n"]]
                if contact.setdefault(r["time_s"], observed) != observed:
                    raise ValueError("Conflicting contact observations at the same time")
    with h5py.File(path / "rollout.hdf5") as f:
        cmd = f["commands"]
        arm = [meta["joint_names"].index(j) for j in ARM_JOINTS]
        targets = cmd["joint_target"][:][:, arm]
        times = f["control/time_s"][:]
        q = f["control/joint_position"][:, :7]
        eligible = mask & np.isin(cmd["stage"][:], [PHASES.index(k) for k in ("push", "hold")])
        rows = np.array([i for i in np.flatnonzero(eligible) if i >= 2 and times[i] in contact])
        if len(rows) < 24 or cmd["learned"][:][rows].any():
            raise ValueError("Insufficient qualified teacher commands")
        features = np.stack(
            [
                push_features(q[i], targets[i - 1], contact[times[i]][:3], contact[times[i]][3])
                for i in rows
            ]
        )
        if dynamic:
            prior_velocity = (targets[rows - 1] - targets[rows - 2]) / np.diff(times)[
                rows - 1, None
            ]
            features = np.column_stack(
                (features, f["control/joint_velocity"][:, :7][rows], prior_velocity)
            )
        velocity = (targets[rows] - targets[rows - 1]) / np.diff(times)[rows, None]
        if not np.isfinite(features).all() or not np.isfinite(velocity).all():
            raise ValueError("Invalid sensor or target stream")
    return meta["episode_id"], features, velocity


def scale_features(x):
    # Isotropic scales within each physical group avoid amplifying near-zero
    # normal components. Normalize each group's aggregate variation.
    return torch.cat(
        [
            group.std(0).norm().clamp_min(1e-6).expand(group.shape[1])
            for group in x.split((7, 7, 3, 1, 7, 7) if x.shape[1] == 32 else (7, 7, 3, 1), dim=1)
        ]
    )


def fit(episodes, output, dynamic):
    names, xs, ys = zip(*episodes, strict=True)
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Use at least two distinct teacher recordings")
    xs, ys = (
        [torch.as_tensor(a, device="cuda", dtype=torch.float32) for a in arrays]
        for arrays in (xs, ys)
    )
    scores = {}
    for k in (1, 8, 24, 64) if dynamic else (8, 24, 64):
        errors = []
        for i, query in enumerate(xs):
            train_x, train_y = torch.cat(xs[:i] + xs[i + 1 :]), torch.cat(ys[:i] + ys[i + 1 :])
            scale = scale_features(train_x)
            pred = torch.cat(
                [
                    predict_velocity(
                        block / scale, train_x / scale, train_y, k, interpolating=dynamic
                    )
                    for block in query.split(128)
                ]
            )
            errors.append((pred - ys[i]).square().mean().sqrt().item())
        scores[k] = errors
    best = min(scores, key=lambda k: np.mean(scores[k]))
    scale = scale_features(torch.cat(xs))
    model = dict(
        joint_names=list(ARM_JOINTS),
        neighbors=best,
        uses_joint_velocities=dynamic,
        scale=scale.cpu(),
        features=(torch.cat(xs) / scale).cpu(),
        velocity=torch.cat(ys).cpu(),
    )
    torch.save(model, output)
    print(
        json.dumps(
            dict(
                episodes=dict(zip(names, map(len, xs), strict=True)),
                leave_one_episode_out_rmse_rad_s=scores,
                neighbors=best,
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempts", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--joint-velocities",
        action="store_true",
        help="Interpolate joint targets using encoder and applied-target velocities",
    )
    args = p.parse_args()
    fit(
        [examples(path, dynamic=args.joint_velocities) for path in args.attempts],
        args.output,
        args.joint_velocities,
    )


if __name__ == "__main__":
    main()
