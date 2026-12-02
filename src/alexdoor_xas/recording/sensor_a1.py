"""Offline supervision admission for normal-start sensor-driven A1 demonstrations."""

import json
from pathlib import Path

import h5py
import numpy as np

from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.qualification.stop import a1_stop_windows_passed
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup, retained_opening_ready
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.rollout import SCHEMA

PURPOSE = "sensor_only_a1_demonstration"


def demonstration_prefix_actions(source, metadata, case, command_count):
    """Recover the teacher's applied A1 deltas after ordinary inspection for a diagnostic."""
    path = Path(source.filename)
    if path.name != "rollout.hdf5" or any(
        metadata.get(key) != case[key] for key in ("condition", "seed")
    ):
        raise ValueError("Teacher prefix requires the same condition and reset seed")
    _, eligible = review_demonstration(path.parent)
    commands = source["commands"]
    start = int(np.flatnonzero(commands["kind"][:] == 1)[0])
    end = start + command_count
    if end >= len(eligible) or not eligible[start:end].all():
        raise ValueError("Teacher prefix contains unavailable or ineligible applied commands")
    rows = slice(start, end + 1)
    indices = [metadata["joint_names"].index(name) for name in ARM_JOINTS]
    targets = commands["joint_target"][rows][:, indices]
    measured = source["control/joint_position"][rows, :7]
    return commands["time_s"][rows], targets - measured


def review_demonstration(directory):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    if not (
        report.get("scope") == PURPOSE
        and report.get("sensor_teacher") is True
        and report.get("recording_complete") is True
        and report.get("demonstration_qualified") is True
        and report.get("safety_stop_passed") is True
        and a1_stop_windows_passed(report)
        and report.get("runner", {}).get("reason") == "observed_task_complete"
        and report.get("policy_commands") == 0
    ):
        raise ValueError("Requires a qualified observed cycle and both independent stops")
    score = report["physical_evaluation"]
    if not (
        score["reference_cycle_success"]
        and score["stabilized"]
        and score["released"]
        and not score["physical_violations"]
        and not score["task_success"]
    ):
        raise ValueError("Incomplete independent functional score")
    with h5py.File(directory / "rollout.hdf5", "r") as raw:
        meta = json.loads(raw["metadata"].attrs["episode"])
        outcome = json.loads(raw["metadata"].attrs["outcome"])
        if not (
            raw.attrs.get("schema") == SCHEMA
            and raw.attrs.get("complete")
            and meta.get("purpose") == PURPOSE
            and meta.get("action_space") == A1_JOINT_DELTA
            and meta.get("split") in ("train", "development")
            and meta.get("clock_semantics") == "native_synchronous_simulation"
            and not any(
                meta.get(k)
                for k in ("intermediate_state", "reference_recording", "reference_prefix_recording")
            )
            and meta.get("checkpoint") in (None, "None")
            and outcome.get("passed")
            and outcome.get("termination") == "observed_task_complete"
            and outcome.get("physical_evaluation") == score
        ):
            raise ValueError("Recording differs from the reviewed sensor demonstration")
        cmd = raw["commands"]
        state = raw["control/time_s"][:]
        stage = cmd["stage"][:]
        kind = cmd["kind"][:]
        active = kind == 1
        if not (
            len(state) == len(active) + 1
            and np.allclose(cmd["time_s"][:], state[:-1], rtol=0, atol=1e-9)
            and (np.diff(state) > 0).all()
            and not cmd["learned"][:].any()
            and not (kind[~active] != 0).any()
            and (cmd["request_width"][:][active] == 7).all()
            and np.isfinite(cmd["joint_target"][:]).all()
            and active.sum() == score["reference_commands"] == report["runner"]["control_steps"]
        ):
            raise ValueError("Invalid joint dispatch sequence")
    order = [
        PHASES.index(name)
        for name in ("approach", "contact", "push", "hold", "release", "stabilize")
    ]
    active_stage = stage[active]
    transitions = (
        active_stage[np.r_[True, np.diff(active_stage) != 0]].tolist() if active.any() else []
    )
    ramp_hold = (
        transitions == [phase for phase in order if phase != PHASES.index("hold")]
        and score.get("hold_criterion") == "retained_opening"
        and score.get("hold_valid") is True
        and score.get("retained_through_release") is True
    )
    if transitions != order and not ramp_hold:
        raise ValueError("Missing ordinary full-cycle phase coverage")
    if ramp_hold:
        runtime = json.loads((directory / "runtime.json").read_text())
        setup, dt = ProbeSetup(**runtime["setup"]), float(runtime["control_dt"])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid pre-release control period")
        release = int(np.flatnonzero(active & (stage == PHASES.index("release")))[0])
        start = release - round(setup.hold_settle_s / dt)
        if start < 0 or not np.all(
            active[start:release] & (stage[start:release] == PHASES.index("push"))
        ):
            raise ValueError("Missing continuous pre-release push")
        angles = []
    eligible = active.copy()
    loaded = np.zeros(len(active), bool)
    with (directory / "evaluator-control-state.jsonl").open() as file:
        for i, (line, timestamp) in enumerate(zip(file, state, strict=True)):
            row = json.loads(line)
            if abs(row["time_s"] - timestamp) > 1e-9:
                raise ValueError("Evaluator and control clocks differ")
            if i:
                k = i - 1
                if row["reference_command"] != bool(active[k]) or row["learned_command"]:
                    raise ValueError("Evaluator action source differs from the applied command")
                eligible[k] &= not row["physical_violations"]
                loaded[k] = row["valid_contact"]
                if ramp_hold and start <= k < release:
                    angles.append(row["opening_angle_rad"])
    if ramp_hold:
        held = slice(start, release)
        if not (
            (eligible[held] & loaded[held]).all()
            and np.allclose(np.diff(state[start : release + 1]), dt, rtol=0, atol=1e-9)
            and retained_opening_ready(
                angles, np.deg2rad(0.8 * score["expert_reference_deg"]), setup, dt
            )
        ):
            raise ValueError("Incomplete physical hold during pre-release push")
    contact = stage == PHASES.index("contact")
    eligible[contact] &= ~np.maximum.accumulate(loaded[contact]) | loaded[contact]
    carrying = np.isin(stage, [PHASES.index("push"), PHASES.index("hold")])
    eligible[carrying] &= loaded[carrying]
    if set(stage[eligible]) != set(stage[active]):
        raise ValueError("A phase has no eligible sensor commands")
    return meta, eligible
