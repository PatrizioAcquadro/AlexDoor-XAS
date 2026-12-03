#!/usr/bin/env python
"""Compare recorded and deployed temporal ACT inputs on a sensor-teacher recording."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.assets.purdue import ARM_JOINTS  # noqa: E402
from alexdoor_xas.dataset.temporal import prepare_temporal, raw_streams  # noqa: E402
from alexdoor_xas.policies.act.native_temporal import NativeTemporalEvents  # noqa: E402
from alexdoor_xas.policies.temporal import (  # noqa: E402
    CausalObservationBuilder,
    IncrementalObservationBuilder,
    TemporalConfig,
)
from alexdoor_xas.recording.sensor_a1 import PURPOSE, TAKEOVER  # noqa: E402


def verify(path, scratch=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for image preprocessing")
    with h5py.File(path, "r") as f:
        meta = json.loads(f["metadata"].attrs["episode"])
        if meta.get("purpose") not in (PURPOSE, TAKEOVER) or meta["split"] not in (
            "train",
            "development",
        ):
            raise ValueError("Expected a train/development sensor demonstration attempt")
        config = TemporalConfig(**meta["observation_config"])
        streams, _, times, gen = raw_streams(f, config)
        if len(np.unique(gen)) != 1:
            raise ValueError("Expected one normal-start reset generation")
        offline = CausalObservationBuilder(config, streams, episode_id=meta["episode_id"])
        live = IncrementalObservationBuilder(
            config,
            episode_id=meta["episode_id"],
            generation=gen[0],
            feedback_contract=json.loads(f["metadata"].attrs["feedback_contract"]),
        )
        control, cmd, fb, captures = (
            f[k] for k in ("control", "commands", "physics_feedback", "captures")
        )
        q, dq, frame = (control[k][:] for k in ("joint_position", "joint_velocity", "frame"))
        ft, fa, torque, healthy, present = (
            fb[k][:] for k in ("time_s", "available_s", "torque_nm", "healthy", "present")
        )
        ct, targets, stage = (cmd[k][:] for k in ("time_s", "joint_target", "stage"))
        robot = SimpleNamespace(
            generation=int(gen[0]),
            device="cuda:0",
            arm_ids=[meta["joint_names"].index(k) for k in ARM_JOINTS],
        )
        events = NativeTemporalEvents(robot, config)
        observation = SimpleNamespace(generation=int(gen[0]))
        images = {int(v): i for i, v in enumerate(captures["frame"][:])}
        # Check both sides of phase boundaries as well as periodic and terminal samples.
        edges = np.flatnonzero(np.diff(stage)) + 1
        queries = (
            set(range(0, len(times), round(1 / config.control_dt_s)))
            | set(edges)
            | set(edges - 1)
            | {len(times) - 1}
        )
        cursor = compared = ready = image_count = 0
        for i, t in enumerate(times):
            if i:
                robot.targets = targets[i - 1 : i]
                events.event("command", dict(request_s=ct[i - 1]))
            while cursor < len(ft) and fa[cursor] <= t:
                feedback = SimpleNamespace(
                    timestamp_s=ft[cursor],
                    available_s=fa[cursor],
                    healthy=healthy[cursor],
                    reason="",
                    torque_nm=torque[cursor] if present[cursor] else None,
                )
                events.event("feedback", SimpleNamespace(feedback=feedback))
                cursor += 1
            sensor = dict(time_s=t, frame=frame[i], joint_position=q[i], joint_velocity=dq[i])
            if int(frame[i]) in images:
                row = images[int(frame[i])]
                sensor.update({k: captures[k][row] for k in ("rgb", "depth_m", "valid_depth")})
            for event in events(sensor, observation):
                image_count += event["field"] == "images"
                live.append(**event)
            if i in queries:
                a, b = offline.build(t, gen[i]), live.build(t)
                for k in ("ready", "image_source_index", "image_times", "robot_times"):
                    np.testing.assert_array_equal(a[k], b[k], err_msg=f"{k} at {t}")
                for k in a["obs"]:
                    np.testing.assert_array_equal(a["obs"][k], b["obs"][k], err_msg=f"{k} at {t}")
                compared += 1
                ready += int(a["ready"])
        if cursor != len(ft) or image_count != len(streams["images"]["acquired"]):
            raise ValueError("Incomplete feedback or image coverage")
        # Exercise the publication path on a diagnostic-only copy. The
        # independently recorded full robot state uses the asset's joint ordering.
        with TemporaryDirectory(dir=scratch) as work:
            prepared = Path(work) / "diagnostic.hdf5"
            prepare_temporal(path, prepared, config, image_compression="lzf")
            with h5py.File(prepared) as file:
                actual = file["actions/delta"][:]
                measured = control["robot_joint_position"][:-1, :][:, robot.arm_ids]
                expected = targets[:, robot.arm_ids] - measured
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
                np.testing.assert_array_equal(file["actions/time"][:], times[:-1])
                if file["actions/eligible"][:].any():
                    raise ValueError("Diagnostic rows became training labels")
        return dict(
            source=str(path),
            episode=meta["episode_id"],
            gpu=torch.cuda.get_device_name(),
            control_states=len(times),
            torque_samples=cursor,
            policy_frames=image_count,
            compared_snapshots=compared,
            compared_action_rows=len(actual),
            ready_snapshots=ready,
            scope="recorded_sensor_input_parity",
            passed=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scratch", type=Path, help="Temporary space for the diagnostic prepared store"
    )
    args = parser.parse_args()
    result = verify(args.recording, args.scratch)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result), flush=True)
