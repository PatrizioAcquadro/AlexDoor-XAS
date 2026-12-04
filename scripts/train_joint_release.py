"""Fit a joint-space withdrawal velocity field from admitted sensor-teacher releases."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.joint_release import panel_basis
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.sensor_a1 import PURPOSE, TAKEOVER


def prepare(manifest, *, frames=None):
    clips = {}
    for record in json.loads(manifest.read_text())["records"]:
        if record["split"] != "train":
            continue
        name = record["episode_id"]
        with h5py.File(record["path"]) as prepared, h5py.File(prepared.attrs["source"]) as raw:
            meta = json.loads(raw["metadata"].attrs["episode"])
            outcome = json.loads(raw["metadata"].attrs["outcome"])
            score = outcome["physical_evaluation"]
            success = (
                "mixed_cycle_success" if meta["purpose"] == TAKEOVER else "reference_cycle_success"
            )
            if not (
                meta["purpose"] in (PURPOSE, TAKEOVER)
                and meta["split"] == "train"
                and raw.attrs["complete"]
                and outcome["termination"] == "observed_task_complete"
                and score[success]
                and score["released"]
                and score["stabilized"]
                and not score["physical_violations"]
            ):
                raise ValueError("Release training requires admitted sensor-teacher sources")
            commands = raw["commands"]
            release = np.flatnonzero(commands["stage"][:] == PHASES.index("release"))
            times = commands["time_s"][:]
            labels = prepared["actions/time"][:]
            idx = np.searchsorted(labels, times[release] - 1e-9)
            indexed = prepared["decision_time"][record["strata"]["release"]]
            if not (
                name == meta["episode_id"]
                and name not in clips
                and len(idx) > 1
                and idx[0] > 0
                and np.all(np.diff(idx) == 1)
                and len(indexed) == len(idx)
                and np.allclose(indexed, times[release], atol=1e-8, rtol=0)
                and np.allclose(labels[idx], indexed, atol=1e-8, rtol=0)
                and prepared["actions/eligible"][idx].all()
                and not commands["learned"][release].any()
            ):
                raise ValueError(f"Unqualified or misaligned release commands for {name}")
            sel = slice(idx[0] - 1, idx[-1] + 1)
            targets = prepared["target/values"][sel]
            arm = [meta["joint_names"].index(joint) for joint in ARM_JOINTS]
            original = commands["joint_target"][release[0] - 1 : release[-1] + 1][:, arm]
            if targets.shape != original.shape or not np.allclose(
                targets, original, atol=1e-7, rtol=0
            ):
                raise ValueError(
                    f"Prepared targets differ from the applied right-arm targets for {name}"
                )
            dt = np.diff(labels[sel])
            if (
                not np.isfinite(targets).all()
                or not np.allclose(dt, dt[0], atol=1e-8, rtol=0)
                or dt[0] <= 0
            ):
                raise ValueError("Invalid release target stream")
            clips[name] = np.column_stack((labels[sel] - labels[sel][0], targets - targets[0]))
            if frames is not None:
                # These are calibrated FK positions of the submitted joint targets.
                # Use the taught retreat to identify its direction in the robot base.
                pos = commands["applied_tool_position"]
                inward = pos[release[0] - 1] - pos[release[-1]]
                root = np.asarray(json.loads(raw["metadata"].attrs["calibration"])["root_world"])
                frames[name] = (targets[0], root[:3, :3].T @ panel_basis(inward))
    return clips


def fit(clips):
    # Each demonstration gets one vote at each supported displacement, irrespective of duration.
    paths = [torch.as_tensor(c, device="cuda", dtype=torch.float64) for c in clips]
    ends = torch.stack([p[-1, 1:] for p in paths])
    axis = torch.nn.functional.normalize(torch.nn.functional.normalize(ends, dim=1).mean(0), dim=0)
    limit = torch.median(ends @ axis)
    if limit <= 0:
        raise ValueError("No common demonstrated withdrawal direction")
    knots = torch.linspace(0, 1, 33, device="cuda", dtype=axis.dtype) * limit
    curves = []
    for path in paths:
        s = path[:-1, 1:] @ axis
        speed = path[:, 1:].diff(dim=0) / path[:, :1].diff(dim=0)
        distance = (knots[:, None] - s) / (knots[1] - knots[0])
        weights = (-0.5 * distance.square()).softmax(dim=1)
        velocities = weights @ speed
        velocities[knots > (path[-1, 1:] @ axis)] = torch.nan
        curves.append(velocities)
    velocity = torch.nanmedian(torch.stack(curves), dim=0).values
    if not torch.isfinite(velocity).all() or not (velocity @ axis > 0).all():
        raise ValueError("Demonstrations do not support continuous outward motion")
    return dict(
        joint_names=list(ARM_JOINTS),
        progress_axis=axis.tolist(),
        progress_rad=knots.tolist(),
        target_velocity_rad_s=velocity.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ["prepare", "fit"]:
        sub = stages.add_parser(name)
        sub.add_argument("source", type=Path)
        sub.add_argument("output", type=Path)
        if name == "prepare":
            sub.add_argument("--frame-output", type=Path)
        else:
            sub.add_argument("--frame", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        frames = {} if args.frame_output else None
        clips = prepare(args.source, frames=frames)
        if not clips:
            raise ValueError("No qualified training releases")
        np.savez_compressed(args.output, **clips)
        if frames is not None:
            # Keep an observed reference posture from the center of the training set.
            median = np.median([q for q, _ in frames.values()], axis=0)
            name = min(frames, key=lambda k: np.linalg.norm(frames[k][0] - median))
            q, frame = frames[name]
            args.frame_output.write_text(
                json.dumps(
                    dict(
                        episode_id=name,
                        training_episode_ids=list(clips),
                        joint_position_rad=q.tolist(),
                        frame_in_robot_base=frame.tolist(),
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
        return
    with np.load(args.source, allow_pickle=False) as archive:
        names = archive.files
        clips = [archive[name] for name in names]
    model = fit(clips)
    if args.frame:
        ref = json.loads(args.frame.read_text())
        if ref.pop("training_episode_ids") != names or ref["episode_id"] not in names:
            raise ValueError("Withdrawal reference and training clips differ")
        model["withdrawal_reference"] = ref
    model.update(
        training_episode_ids=names, teacher_release_commands=sum(len(c) - 1 for c in clips)
    )
    args.output.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
