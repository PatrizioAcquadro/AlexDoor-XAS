import json

import h5py
import numpy as np
import pytest

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.sensor_a1 import (
    PURPOSE,
    TAKEOVER,
    demonstration_prefix_actions,
    review_demonstration,
)


@pytest.mark.parametrize("partial", [False, True])
def test_demonstration_prefix_uses_named_arm_targets_after_inspection(
    tmp_path, monkeypatch, partial
):
    names = ["NECK_Y", *reversed(ARM_JOINTS)]
    meta = dict(joint_names=names, condition="dim", seed=7)
    eligible = np.array([False, True, True, False, True])

    def review(path, *, approach_only=False, push_only=False):
        if not partial:
            return meta, eligible
        if approach_only:
            return meta, np.array([False, True, False, False, False])
        if push_only:
            return meta, np.array([False, False, True, False, True])
        raise ValueError("Incomplete cycle")

    if partial:
        (tmp_path / "report.json").write_text(
            json.dumps(dict(scope=PURPOSE, demonstration_qualified=False))
        )
    monkeypatch.setattr("alexdoor_xas.recording.sensor_a1.review_demonstration", review)
    targets = np.arange(40).reshape(5, 8)
    measured = np.arange(45).reshape(5, 9) * 2
    with h5py.File(tmp_path / "rollout.hdf5", "w") as source:
        source["commands/kind"] = [0, 1, 1, 1, 1]
        source["commands/time_s"] = np.arange(5) / 60
        source["commands/joint_target"] = targets
        source["control/joint_position"] = measured
        times, actions = demonstration_prefix_actions(source, meta, meta, 2)
        np.testing.assert_allclose(times, np.arange(1, 4) / 60)
        np.testing.assert_equal(actions[:2], targets[1:3, 7:0:-1] - measured[1:3, :7])
        with pytest.raises(ValueError, match="ineligible"):
            demonstration_prefix_actions(source, meta, meta, 3)
        with pytest.raises(ValueError, match="seed"):
            demonstration_prefix_actions(source, meta, dict(meta, seed=8), 2)


def write_completed_demonstration(tmp_path, ramp_hold):
    phases = ("inspect", "approach", "contact", "push", "push", "hold", "release", "stabilize")
    if ramp_hold:
        phases = (*phases[:3], *(("push",) * 180), *phases[-2:])
        (tmp_path / "runtime.json").write_text(json.dumps(dict(setup={}, control_dt=1 / 60)))
    n = len(phases)
    active = np.arange(n) > 0
    times = np.arange(n + 1) / 60
    score = dict(
        reference_cycle_success=True,
        stabilized=True,
        released=True,
        physical_violations=[],
        task_success=False,
        reference_commands=int(active.sum()),
    )
    report = dict(
        scope=PURPOSE,
        sensor_teacher=True,
        recording_complete=True,
        demonstration_qualified=True,
        safety_stop_passed=True,
        policy_commands=0,
        post_stop={"passed": True, "duration_s": 2.0},
        post_stop_diagnostic={"passed": True, "duration_s": 4.0},
        runner=dict(reason="observed_task_complete", control_steps=int(active.sum())),
        physical_evaluation=score,
    )
    if ramp_hold:
        score.update(
            hold_criterion="retained_opening",
            hold_valid=True,
            retained_through_release=True,
            expert_reference_deg=50.0,
        )
    with h5py.File(tmp_path / "rollout.hdf5", "x") as file:
        file.attrs.update(schema="b1.policy_rollout.v1", complete=True)
        meta = file.create_group("metadata")
        meta.attrs["episode"] = json.dumps(
            dict(
                purpose=PURPOSE,
                action_space="A1_joint_delta",
                split="train",
                clock_semantics="native_synchronous_simulation",
            )
        )
        meta.attrs["outcome"] = json.dumps(
            dict(passed=True, termination="observed_task_complete", physical_evaluation=score)
        )
        file["control/time_s"] = times
        for key, val in dict(
            time_s=times[:-1],
            stage=[PHASES.index(p) for p in phases],
            kind=active.astype(int),
            learned=np.zeros(n, bool),
            request_width=active.astype(int) * 7,
            joint_target=np.zeros((n, 7)),
        ).items():
            file[f"commands/{key}"] = val
    with (tmp_path / "evaluator-control-state.jsonl").open("x") as file:
        for i, t in enumerate(times):
            print(
                json.dumps(
                    dict(
                        time_s=t,
                        learned_command=False,
                        reference_command=bool(i > 1),
                        valid_contact=3 <= i <= n - 2 if ramp_hold else i in (3, 5, 6),
                        opening_angle_rad=np.deg2rad(45.0),
                        physical_violations=[],
                    )
                ),
                file=file,
            )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    return active, report, path


@pytest.mark.parametrize("ramp_hold", [False, True])
def test_only_completed_sensor_demonstrations_supply_applied_actions(tmp_path, ramp_hold):
    active, report, path = write_completed_demonstration(tmp_path, ramp_hold)
    _, eligible = review_demonstration(tmp_path)
    if ramp_hold:
        assert eligible.tolist() == active.tolist()
        trace = tmp_path / "evaluator-control-state.jsonl"
        rows = list(map(json.loads, trace.read_text().splitlines()))
        for changed in (dict(valid_contact=False), dict(opening_angle_rad=np.deg2rad(39))):
            perturbed = rows.copy()
            perturbed[-4] = perturbed[-4] | changed
            trace.write_text("".join(json.dumps(row) + "\n" for row in perturbed))
            with pytest.raises(ValueError, match="Incomplete physical hold"):
                review_demonstration(tmp_path)
    else:
        assert eligible.tolist() == [False, True, True, False, True, True, True, True]
    for change in (
        dict(scope="frozen_arm_expert_with_inspection"),
        dict(demonstration_qualified=False),
        dict(post_stop_diagnostic={"passed": False}),
        dict(post_stop_diagnostic={"passed": True, "duration_s": None}),
        dict(post_stop="missing"),
        dict(post_stop_diagnostic={"passed": True, "duration_s": 0.2}),
        dict(policy_commands=1),
    ):
        path.write_text(json.dumps(report | change))
        with pytest.raises(ValueError, match="qualified observed cycle"):
            review_demonstration(tmp_path)


def test_phase_only_approach_requires_independently_confirmed_handoff(tmp_path):
    active, report, path = write_completed_demonstration(tmp_path, ramp_hold=True)
    report["demonstration_qualified"] = False
    report["runner"]["reason"] = "stopped_during_push"
    report["physical_evaluation"].update(reference_cycle_success=False, released=False)
    path.write_text(json.dumps(report))
    with h5py.File(tmp_path / "rollout.hdf5", "r+") as raw:
        raw["metadata"].attrs["outcome"] = json.dumps(
            dict(
                passed=False,
                termination="stopped_during_push",
                physical_evaluation=report["physical_evaluation"],
            )
        )
        times = raw["control/time_s"][:]
    observations = [dict(time_s=t, status="contact") for t in times]
    # Native monitoring can inspect the same contact interval on several receipts.
    observations.append(observations[-1].copy())
    contact = tmp_path / "operational-contact.jsonl"
    contact.write_text("".join(json.dumps(row) + "\n" for row in observations))
    with pytest.raises(ValueError, match="qualified observed cycle"):
        review_demonstration(tmp_path)
    _, mask = review_demonstration(tmp_path, approach_only=True)
    assert len(mask) == len(active) and np.flatnonzero(mask).tolist() == [1, 2]
    observations[12]["status"] = "unknown"
    contact.write_text("".join(json.dumps(row) + "\n" for row in observations))
    with pytest.raises(ValueError, match="continuously observed"):
        review_demonstration(tmp_path, approach_only=True)
    observations[12]["status"] = "contact"
    contact.write_text("".join(json.dumps(row) + "\n" for row in observations))
    trace = tmp_path / "evaluator-control-state.jsonl"
    rows = list(map(json.loads, trace.read_text().splitlines()))
    rows[12]["valid_contact"] = False
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Physical contact failed"):
        review_demonstration(tmp_path, approach_only=True)


def test_supported_push_requires_future_loaded_opening_and_stops_at_first_loss(tmp_path):
    _, report, _ = write_completed_demonstration(tmp_path, ramp_hold=True)
    trace = tmp_path / "evaluator-control-state.jsonl"
    rows = list(map(json.loads, trace.read_text().splitlines()))
    observed = tmp_path / "operational-contact.jsonl"
    observed.write_text(
        "".join(json.dumps(dict(time_s=r["time_s"], status="contact")) + "\n" for r in rows)
    )
    with pytest.raises(ValueError, match="No sustained supported opening"):
        review_demonstration(tmp_path, push_only=True)
    for i, row in enumerate(rows):
        row["opening_angle_rad"] = i * 0.001
    rows[80]["valid_contact"] = False
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _, mask = review_demonstration(tmp_path, push_only=True)
    # Half a second at 60 Hz has 30 action intervals, including both endpoints.
    assert np.flatnonzero(mask).tolist() == list(range(3, 50))
    report["post_stop"]["passed"] = False
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="both independent stops"):
        review_demonstration(tmp_path, push_only=True)


def write_completed_takeover(tmp_path, approach_gap, learned):
    active, report, path = write_completed_demonstration(tmp_path, ramp_hold=True)
    report.update(
        scope=TAKEOVER,
        checkpoint="model.pt",
        full_task_eligible=False,
        policy_commands=learned,
        teacher_at_approach_gap_m=approach_gap,
        sensor_teacher=False,
        demonstration_qualified=False,
    )
    score = report["physical_evaluation"]
    score.update(
        reference_cycle_success=False,
        mixed_cycle_success=True,
        learned_commands=learned,
        reference_commands=int(active.sum()) - learned,
    )
    path.write_text(json.dumps(report))
    with h5py.File(tmp_path / "rollout.hdf5", "r+") as f:
        group = f["metadata"].attrs
        meta = json.loads(group["episode"])
        meta.update(
            purpose=TAKEOVER,
            checkpoint="model.pt",
            full_task_eligible=False,
            teacher_at_approach_gap_m=approach_gap,
        )
        group["episode"] = json.dumps(meta)
        group["outcome"] = json.dumps(
            dict(passed=False, termination="observed_task_complete", physical_evaluation=score)
        )
        f["commands/learned"][1 : learned + 1] = True
    trace = tmp_path / "evaluator-control-state.jsonl"
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    for row in rows[2 : learned + 2]:
        row.update(learned_command=True, reference_command=False)
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return active, rows, trace


@pytest.mark.parametrize("approach_gap,learned", [(None, 2), (0.06, 1)])
def test_completed_takeover_masks_policy_prefix_and_rejects_misattribution(
    tmp_path, approach_gap, learned
):
    active, rows, trace = write_completed_takeover(tmp_path, approach_gap, learned)
    with pytest.raises(ValueError):
        review_demonstration(tmp_path)
    _, eligible = review_demonstration(tmp_path, allow_corrections=True)
    np.testing.assert_array_equal(eligible, np.arange(len(active)) > learned)
    rows[4].update(reference_command=False, learned_command=True)
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="action source"):
        review_demonstration(tmp_path, allow_corrections=True)


def test_partial_approach_correction_masks_learner_and_requires_teacher_contact(tmp_path):
    _, rows, _ = write_completed_takeover(tmp_path, 0.06, 1)
    with h5py.File(tmp_path / "rollout.hdf5", "r+") as recording:
        recording["commands/stage"][2:4] = [PHASES.index("approach"), PHASES.index("contact")]
    contact = tmp_path / "operational-contact.jsonl"
    observations = [dict(time_s=r["time_s"], status="contact") for r in rows]
    contact.write_text("".join(json.dumps(r) + "\n" for r in observations))
    _, mask = review_demonstration(tmp_path, approach_only=True)
    assert np.flatnonzero(mask).tolist() == [2, 3]
    observations[12]["status"] = "unknown"
    contact.write_text("".join(json.dumps(r) + "\n" for r in observations))
    with pytest.raises(ValueError, match="continuously observed"):
        review_demonstration(tmp_path, approach_only=True)
    path = tmp_path / "report.json"
    report = json.loads(path.read_text())
    report["teacher_at_approach_gap_m"] = None
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="before contact"):
        review_demonstration(tmp_path, approach_only=True)


def test_supported_push_excludes_learned_withdrawal_after_teacher_hold(tmp_path):
    active, rows, trace = write_completed_takeover(tmp_path, None, 2)
    path = tmp_path / "report.json"
    report = json.loads(path.read_text())
    suffix = len(active) - 5
    report.update(
        teacher_at_turn_deg=32,
        release_checkpoint="release.json",
        release_switch_time_s=suffix / 60,
        policy_commands=7,
    )
    score = report["physical_evaluation"]
    score.update(learned_commands=7, reference_commands=int(active.sum()) - 7)
    path.write_text(json.dumps(report))
    with h5py.File(tmp_path / "rollout.hdf5", "r+") as f:
        meta = f["metadata"].attrs
        episode = json.loads(meta["episode"])
        episode.update(teacher_at_turn_deg=32, release_checkpoint="release.json")
        meta["episode"] = json.dumps(episode)
        outcome = json.loads(meta["outcome"])
        outcome["physical_evaluation"] = score
        meta["outcome"] = json.dumps(outcome)
        f["commands/learned"][suffix:] = True
    for i, row in enumerate(rows):
        if i > 2:
            row["valid_contact"] = True
            row["opening_angle_rad"] = i / 100
        if i > suffix:
            row.update(learned_command=True, reference_command=False)
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "operational-contact.jsonl").write_text(
        "".join(json.dumps(dict(time_s=row["time_s"], status="contact")) + "\n" for row in rows)
    )
    _, eligible = review_demonstration(tmp_path, push_only=True)
    assert eligible.any() and not eligible[:3].any() and not eligible[suffix:].any()
    report["release_switch_time_s"] -= 1 / 60
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Unexpected learned"):
        review_demonstration(tmp_path, push_only=True)
