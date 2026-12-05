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
TAKEOVER = "sensor_teacher_takeover_diagnostic"


def demonstration_prefix_actions(source, metadata, case, command_count):
    """Recover the teacher's applied A1 deltas after ordinary inspection for a diagnostic."""
    path = Path(source.filename)
    if path.name != "rollout.hdf5" or any(
        metadata.get(key) != case[key] for key in ("condition", "seed")
    ):
        raise ValueError("Teacher prefix requires the same condition and reset seed")
    try:
        _, eligible = review_demonstration(path.parent)
    except ValueError:
        report = json.loads((path.parent / "report.json").read_text())
        if report.get("scope") != PURPOSE or report.get("demonstration_qualified") is not False:
            raise
        _, approach = review_demonstration(path.parent, approach_only=True)
        _, push = review_demonstration(path.parent, push_only=True)
        eligible = approach | push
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


def review_contact_segment(directory, state, stage, teacher_rows, learned, *, push_only):
    """Review the first handoff using both observed and independently scored contact."""
    with (directory / "operational-contact.jsonl").open() as log:
        observed = {}
        for row in map(json.loads, log):
            # Load observations and command receipts can log the same control tick.
            if observed.setdefault(row["time_s"], row["status"]) != row["status"]:
                raise ValueError("Ambiguous contact observation timestamp")
    physical = np.zeros(len(state), bool)
    angles = np.zeros(len(state))
    with (directory / "evaluator-control-state.jsonl").open() as log:
        for i, (line, t) in enumerate(zip(log, state, strict=True)):
            row = json.loads(line)
            if abs(row["time_s"] - t) > 1e-9 or (
                i
                and (
                    row["reference_command"] != bool(teacher_rows[i - 1])
                    or row["learned_command"] != bool(learned[i - 1])
                    or row["physical_violations"]
                )
            ):
                raise ValueError("Independent trace differs from the sensor teacher recording")
            physical[i] = row.get("valid_contact", False)
            angles[i] = row.get("opening_angle_rad", 0.0)
    runtime = json.loads((directory / "runtime.json").read_text())
    dt = float(runtime["control_dt"])
    sustain = ProbeSetup(**runtime["setup"]).sustain_s
    push = teacher_rows & (stage == PHASES.index("push"))
    if not push.any() or not 0 < dt <= sustain:
        raise ValueError("No sustained teacher push after approach")
    start = int(np.flatnonzero(push)[0])
    window = int(np.ceil(sustain / dt - 1e-9))
    if not np.allclose(np.diff(state), dt, rtol=0, atol=1e-9):
        raise ValueError("Incomplete contact verification interval")
    sensed = np.asarray([observed.get(t) == "contact" for t in state])
    if push_only:
        # Retain only the initial continuous supported push. Verify the outcome
        # of each action over the following sustain interval, including its end.
        contact = physical & sensed
        good = push & contact[:-1] & contact[1:]
        length = int(np.logical_and.accumulate(good[start:]).sum())
        candidates = np.arange(start, start + length - window + 1)
        rows = np.zeros(len(stage), bool)
        rows[candidates] = angles[candidates + window] > angles[candidates]
        if not rows.any():
            raise ValueError("No sustained supported opening after teacher handoff")
        return rows
    first = int(np.flatnonzero(teacher_rows)[0])
    phases = stage[first:start]
    if not (
        len(phases)
        and teacher_rows[first:start].all()
        and phases[np.r_[True, np.diff(phases) != 0]].tolist()
        == [PHASES.index("approach"), PHASES.index("contact")]
    ):
        raise ValueError("Incomplete teacher approach and acquisition")
    last = start + window
    if last >= len(state) or not push[start:last].all():
        raise ValueError("Incomplete contact verification interval")
    if not sensed[start : last + 1].all():
        raise ValueError("Contact was not continuously observed at approach handoff")
    if not physical[start : last + 1].all():
        raise ValueError("Physical contact failed during the approach handoff")
    return teacher_rows & (np.arange(len(stage)) < start)


def review_demonstration(
    directory, *, allow_corrections=False, approach_only=False, push_only=False
):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    partial = approach_only or push_only
    if sum((allow_corrections, approach_only, push_only)) > 1:
        raise ValueError("Select one supervision scope")
    approach_gap = report.get("teacher_at_approach_gap_m")
    precontact_takeover = (
        type(approach_gap) in (int, float) and np.isfinite(approach_gap) and approach_gap > 0
    )
    correction = report.get("scope") == TAKEOVER and (
        allow_corrections or push_only or (approach_only and precontact_takeover)
    )
    ordinary = (
        report.get("scope") == PURPOSE
        and report.get("sensor_teacher") is True
        and (partial or report.get("demonstration_qualified") is True)
        and report.get("policy_commands") == 0
    )
    if approach_only and not (ordinary or correction):
        raise ValueError("Approach supervision requires a sensor teacher before contact")
    if not (
        (ordinary or correction)
        and report.get("recording_complete") is True
        and report.get("safety_stop_passed") is True
        and a1_stop_windows_passed(report)
        and (partial or report.get("runner", {}).get("reason") == "observed_task_complete")
    ):
        raise ValueError("Requires a qualified observed cycle and both independent stops")
    score = report["physical_evaluation"]
    if score is None or score["physical_violations"] or score["task_success"]:
        raise ValueError("Missing or invalid physical teacher evaluation")
    if not partial and not (
        score.get("mixed_cycle_success" if correction else "reference_cycle_success") is True
        and score["stabilized"]
        and score["released"]
    ):
        raise ValueError("Incomplete independent functional score")
    with h5py.File(directory / "rollout.hdf5", "r") as raw:
        meta = json.loads(raw["metadata"].attrs["episode"])
        outcome = json.loads(raw["metadata"].attrs["outcome"])
        if correction:
            valid_origin = (
                meta.get("split") == "train"
                and report.get("full_task_eligible") is False
                and meta.get("full_task_eligible") is False
                and meta.get("checkpoint") not in (None, "", "None")
                and meta["checkpoint"] == report.get("checkpoint")
                and meta.get("push_checkpoint") == report.get("push_checkpoint")
                and meta.get("teacher_at_turn_deg") == report.get("teacher_at_turn_deg")
                and meta.get("teacher_at_approach_gap_m") == approach_gap
                and outcome.get("passed") is False
                and not score["reference_cycle_success"]
            )
        else:
            valid_origin = meta.get("checkpoint") in (None, "None") and (
                partial or outcome.get("passed")
            )
        if not (
            raw.attrs.get("schema") == SCHEMA
            and raw.attrs.get("complete")
            and meta.get("purpose") == report["scope"]
            and meta.get("action_space") == A1_JOINT_DELTA
            and meta.get("split") in ("train", "development")
            and meta.get("clock_semantics") == "native_synchronous_simulation"
            and not any(
                meta.get(k)
                for k in ("intermediate_state", "reference_recording", "reference_prefix_recording")
            )
            and valid_origin
            and outcome.get("termination") == report["runner"]["reason"]
            and outcome.get("physical_evaluation") == score
        ):
            raise ValueError("Recording differs from the reviewed sensor demonstration")
        cmd = raw["commands"]
        state = raw["control/time_s"][:]
        stage = cmd["stage"][:]
        kind = cmd["kind"][:]
        active = kind == 1
        learned = cmd["learned"][:].astype(bool)
        teacher_rows = active & ~learned
        if correction:
            expert = np.flatnonzero(teacher_rows)
            prefix = np.flatnonzero(learned)
            if not (
                len(prefix)
                and len(expert)
                and prefix[0] < expert[0]
                and active[prefix[0] :].all()
                and teacher_rows[expert[0] : expert[-1] + 1].all()
                and learned.sum() == score["learned_commands"] == report["policy_commands"]
            ):
                raise ValueError("Expected a learned prefix and a continuous teacher correction")
            suffix = expert[-1] + 1
            if suffix < len(active) and not (
                push_only
                and report.get("teacher_at_turn_deg") is not None
                and meta.get("release_checkpoint") == report.get("release_checkpoint")
                and report.get("release_checkpoint")
                and report.get("release_switch_time_s") is not None
                and abs(cmd["time_s"][suffix] - report["release_switch_time_s"]) < 1e-8
                and learned[suffix:].all()
            ):
                raise ValueError("Unexpected learned commands after the teacher correction")
        if not (
            len(state) == len(active) + 1
            and np.allclose(cmd["time_s"][:], state[:-1], rtol=0, atol=1e-9)
            and (np.diff(state) > 0).all()
            and (not learned.any() or (correction and active[learned].all()))
            and not (kind[~active] != 0).any()
            and (cmd["request_width"][:][active] == 7).all()
            and np.isfinite(cmd["joint_target"][:]).all()
            and teacher_rows.sum() == score["reference_commands"]
            and active.sum() == report["runner"]["control_steps"]
        ):
            raise ValueError("Invalid joint dispatch sequence")
    if partial:
        return meta, review_contact_segment(
            directory, state, stage, teacher_rows, learned, push_only=push_only
        )
    order = [
        PHASES.index(name)
        for name in ("approach", "contact", "push", "hold", "release", "stabilize")
    ]
    active_stage = stage[teacher_rows]
    if correction:
        if approach_gap is None:
            order = order[order.index(PHASES.index("push")) :]
        elif not np.isfinite(approach_gap) or approach_gap <= 0:
            raise ValueError("Invalid measured approach trigger")
        elif active_stage[0] == PHASES.index("contact"):
            # An already aligned hand can begin contact acquisition on the first teacher tick.
            order = order[1:]
    transitions = (
        active_stage[np.r_[True, np.diff(active_stage) != 0]].tolist() if teacher_rows.any() else []
    )
    ramp_hold = (
        transitions == [phase for phase in order if phase != PHASES.index("hold")]
        and score.get("hold_criterion") == "retained_opening"
        and score.get("hold_valid") is True
        and score.get("retained_through_release") is True
    )
    if transitions != order and not ramp_hold:
        raise ValueError("Missing required teacher phases")
    if ramp_hold:
        runtime = json.loads((directory / "runtime.json").read_text())
        setup, dt = ProbeSetup(**runtime["setup"]), float(runtime["control_dt"])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid pre-release control period")
        release = int(np.flatnonzero(teacher_rows & (stage == PHASES.index("release")))[0])
        start = release - round(setup.hold_settle_s / dt)
        if start < 0 or not np.all(
            teacher_rows[start:release] & (stage[start:release] == PHASES.index("push"))
        ):
            raise ValueError("Missing continuous pre-release push")
        angles = []
    eligible = teacher_rows.copy()
    loaded = np.zeros(len(active), bool)
    with (directory / "evaluator-control-state.jsonl").open() as file:
        for i, (line, timestamp) in enumerate(zip(file, state, strict=True)):
            row = json.loads(line)
            if abs(row["time_s"] - timestamp) > 1e-9:
                raise ValueError("Evaluator and control clocks differ")
            if i:
                k = i - 1
                if row["reference_command"] != bool(teacher_rows[k]) or row[
                    "learned_command"
                ] != bool(learned[k]):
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
    if set(stage[eligible]) != set(stage[teacher_rows]):
        raise ValueError("A phase has no eligible sensor commands")
    return meta, eligible
