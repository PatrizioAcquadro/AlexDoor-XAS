"""Fit and compare joint approaches on the same reviewed sensor-teacher commands."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.act.execution import ContactPushPolicy
from alexdoor_xas.policies.joint_approach import approach_features, feature_scale
from alexdoor_xas.policies.joint_push import predict_velocity
from alexdoor_xas.recording.sensor_a1 import review_demonstration


def examples(path, endpoint=False):
    meta, approach = review_demonstration(path, approach_only=True)
    _, push = review_demonstration(path, push_only=True)
    if meta["split"] != "train":
        raise ValueError("Expected training teacher supervision")
    dt = float(meta["control_dt"])
    with h5py.File(path / "rollout.hdf5") as f:
        c = f["commands"]
        t = c["time_s"][:]
        np.testing.assert_allclose(t, f["control/time_s"][:-1], rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.diff(t), dt, rtol=0, atol=1e-8)
        start = np.flatnonzero(push)[0]
        # Include supported acquisition through the existing sustained-contact switch.
        mask = approach | (push & (t <= t[start] + ContactPushPolicy.contact_duration_s + 1e-9))
        eligible = np.flatnonzero(mask)
        if c["learned"][:][mask].any():
            raise ValueError("Learner command in approach supervision")
        needed = set(t[eligible])
        observed = {}
        with (path / "operational-contact.jsonl").open() as stream:
            for row in map(json.loads, stream):
                d = row.get("decision") or {}
                if row["time_s"] not in needed or "patch_from_tool_m" not in d:
                    continue
                value = (d["patch_from_tool_m"], d["observed_normal"], d["tool_axis"])
                if observed.setdefault(row["time_s"], value) != value:
                    raise ValueError("Conflicting tool or patch at one decision time")
        if observed.keys() != needed:
            raise ValueError("Teacher rows require synchronized measured patch and joint actions")
        arm = [meta["joint_names"].index(name) for name in ARM_JOINTS]
        targets = c["joint_target"][:][:, arm]
        q, dq = (f["control/" + k][:, :7] for k in ("joint_position", "joint_velocity"))
        # Average over the ACT dispatch interval. Every label in the interval
        # must be reviewed. Only the measured starting state enters the features.
        rows = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, 6).all(axis=1))
        rows = rows[rows > 0]
        if not len(rows):
            raise ValueError("No supported teacher approach windows")
        offset, normal, axis = np.moveaxis(np.asarray([observed[t[i]] for i in rows]), 1, 0)
        x = approach_features(q[rows], dq[rows], targets[rows - 1], offset, normal, axis)
        y = targets[rows + 5]
        if not endpoint:
            y = (y - targets[rows - 1]) / (6 * dt)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite training observations or targets")
    return meta, x, y


def fit(episodes, folder, endpoint=False):
    metas, xs, ys = zip(*episodes, strict=True)
    ids = [m["episode_id"] for m in metas]
    asset, dt = metas[0]["robot_asset"], metas[0]["control_dt"]
    if (
        len(set(ids)) != len(ids)
        or len(ids) < 2
        or any(m["robot_asset"] != asset or m["control_dt"] != dt for m in metas)
    ):
        raise ValueError("Need distinct compatible teacher episodes")
    xs, ys = (
        [torch.as_tensor(a, device="cuda", dtype=torch.float32) for a in items]
        for items in (xs, ys)
    )
    folder.mkdir(exist_ok=False, parents=True)
    summary = dict(
        episodes=dict(zip(ids, map(len, xs), strict=True)),
        models={},
        target="six_tick_setpoint" if endpoint else "mean_setpoint_velocity",
    )
    for mode, width in (("patch", 27), ("proprioception", 21)):
        data = [a[:, :width] for a in xs]
        errors = {}
        for k in (8, 24, 64):
            if min(sum(map(len, xs)) - len(x) for x in xs) < k:
                continue
            folds = []
            for i, x in enumerate(data):
                train_x = torch.cat(data[:i] + data[i + 1 :])
                train_y = torch.cat(ys[:i] + ys[i + 1 :])
                scale = feature_scale(train_x)
                center = train_x.mean(0)
                pred = predict_velocity(
                    (x - center) / scale, (train_x - center) / scale, train_y, k
                )
                folds.append((pred - ys[i]).square().mean().sqrt().item())
            errors[k] = folds
        if not errors:
            raise ValueError("Insufficient independent teacher windows to choose neighbors")
        k = min(errors, key=lambda v: np.mean(errors[v]))
        train_x = torch.cat(data)
        scale = feature_scale(train_x)
        center = train_x.mean(0)
        torch.save(
            dict(
                format="observed-joint-approach-endpoint-v1"
                if endpoint
                else "observed-joint-approach-v1",
                joint_names=list(ARM_JOINTS),
                robot_asset=asset,
                dt=dt,
                episodes=ids,
                use_patch=width == 27,
                features=((train_x - center) / scale).cpu(),
                center=center.cpu(),
                **{"target" if endpoint else "velocity": torch.cat(ys).cpu()},
                scale=scale.cpu(),
                neighbors=k,
            ),
            folder / (mode + ".pt"),
        )
        metric = (
            "leave_one_episode_out_rmse_rad" if endpoint else "leave_one_episode_out_rmse_rad_s"
        )
        summary["models"][mode] = {"neighbors": k, metric: errors}
    (folder / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--endpoint", action="store_true", help="Predict the six-tick applied joint target"
    )
    args = parser.parse_args()
    fit([examples(path, args.endpoint) for path in args.attempts], args.output, args.endpoint)
