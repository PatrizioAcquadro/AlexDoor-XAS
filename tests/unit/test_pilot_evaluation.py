"""Independent evaluator gates cannot turn coasting or a stop into task completion."""

import numpy as np
import pytest

from alexdoor_xas.qualification.pilot_evaluation import (
    PilotEvaluation,
    autonomous_opening_result,
    coasting_finish_result,
    pilot_task_passed,
    recorded_coasting_finish,
)
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup


def test_exit_status_selects_the_configured_task():
    report = dict(passed=False, full_task_eligible=True, recording_complete=True)
    assert not pilot_task_passed(report)
    assert pilot_task_passed(dict(report, passed=True))
    report.update(release_coast_time_s=1.51, coasting_finish={"passed": True})
    assert pilot_task_passed(report)
    assert not pilot_task_passed(dict(report, recording_complete=False))
    assert not pilot_task_passed(dict(report, full_task_eligible=False))
    assert not pilot_task_passed(dict(report, passed=True, coasting_finish={"passed": False}))
    del report["coasting_finish"]
    assert not pilot_task_passed(dict(report, passed=True))


def test_autonomous_opening_uses_sustained_angle_and_both_stops():
    physical = dict(
        expert_reference_deg=50,
        controlled_opening_deg=40,
        raw_max_opening_deg=49,
        learned_commands=100,
        reference_commands=0,
        physical_violations=[],
        released=False,
    )
    report = dict(
        full_task_eligible=True,
        physical_evaluation=physical,
        post_stop=dict(passed=True, duration_s=2),
        post_stop_diagnostic=dict(passed=True, duration_s=4),
    )
    assert autonomous_opening_result(report)["passed"]
    physical["controlled_opening_deg"] = 39
    assert not autonomous_opening_result(report)["passed"]
    physical["controlled_opening_deg"] = 45
    report["post_stop"]["passed"] = False
    assert not autonomous_opening_result(report)["passed"]
    physical["reference_commands"] = 10
    with pytest.raises(ValueError, match="ordinary learned"):
        autonomous_opening_result(report)


def row(t, **changed):
    return (
        dict(
            time_s=t,
            opening_angle_rad=np.deg2rad(45),
            native_force_n=[1.0, 1.0],
            native_gap_m=[0.0, 0.0],
            physical_violations=[],
            footprint_inside=True,
            material_error_m=0.0,
            material_orientation_error_rad=0.0,
            learned_command=True,
            surface_separation_m=0.0,
            applied_withdrawal_m=-0.001,
            applied_tracking_error_m=0.0,
            commanded_withdrawal=False,
        )
        | changed
    )


def test_coasting_finish_requires_retained_clearance_after_a_loaded_learned_switch():
    setup = ProbeSetup()
    report = dict(
        full_task_eligible=True,
        physical_evaluation=dict(reference_commands=0, physical_violations=[]),
        observed_opening_goal_deg=42,
        release_switch_time_s=0.0,
        stop_sim_time_s=121 / 60,
        post_stop=dict(passed=True, duration_s=2),
        post_stop_diagnostic=dict(passed=True, duration_s=4),
        runner=dict(reason="observed_task_complete"),
    )
    initial = row(
        0.0, valid_contact=True, loaded=True, tool_position=[0, 0, 0], panel_normal=[1, 0, 0]
    )
    rows = [initial] + [
        row(
            i / 60,
            loaded=False,
            valid_contact=False,
            tool_position=[-0.03, 0, 0],
            native_force_n=[0, 0],
            surface_separation_m=0.03,
            actual_joint_speed_peak_rad_s=0,
            door_speed_rad_s=0,
        )
        for i in range(1, 122)
    ]
    assert coasting_finish_result(report, rows, setup, 1 / 60)["passed"]
    observed = dict(
        report, withdrawal_reference="last_confirmed_contact", release_switch_time_s=1 / 60
    )
    assert coasting_finish_result(observed, rows, setup, 1 / 60)["passed"]
    recontact = rows.copy()
    recontact[3] = dict(initial, time_s=3 / 60)
    assert not coasting_finish_result(observed, recontact, setup, 1 / 60)["physical"]
    mixed = dict(report, full_task_eligible=False)
    assert recorded_coasting_finish(mixed, rows, setup, 1 / 60)["passed"]
    with pytest.raises(ValueError, match="ordinary learned"):
        coasting_finish_result(mixed, rows, setup, 1 / 60)
    report["post_stop_diagnostic"]["passed"] = False
    assert not coasting_finish_result(report, rows, setup, 1 / 60)["passed"]
    report["post_stop_diagnostic"]["passed"] = True
    rows[100]["opening_angle_rad"] = np.deg2rad(40)
    assert not coasting_finish_result(report, rows, setup, 1 / 60)["physical"]
    rows[100]["opening_angle_rad"] = np.deg2rad(42)
    rows[0]["valid_contact"] = False
    assert not coasting_finish_result(report, rows, setup, 1 / 60)["physical"]


def holding():
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60)
    for tick in range(1, 211):
        score.update(row(tick / 60))
    assert score.result()["hold_valid"]
    return score


def release(score, *, learned=True):
    for tick in range(211, 231):
        score.update(
            row(
                tick / 60,
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
                learned_command=learned,
                commanded_withdrawal=True,
                applied_withdrawal_m=0.02,
                surface_separation_m=0.02,
            )
        )


def test_complete_controlled_hold_and_commanded_release_pass():
    score = holding()
    release(score)
    result = score.result()
    assert result["task_success"] and result["released"]
    assert result["controlled_fraction_of_expert"] == pytest.approx(0.9)
    assert result["contact_losses"] == 0


@pytest.mark.parametrize(
    "rate,retreat,reclose,intent,expected",
    [
        (0.8, 0.02, False, True, True),
        (1.5, 0.02, False, True, False),
        (0.8, 0.0, False, True, False),
        (0.8, 0.02, True, True, False),
        (0.8, 0.02, False, False, False),
    ],
)
def test_retained_opening_requires_slow_exit_actual_withdrawal_and_clearance(
    rate, retreat, reclose, intent, expected
):
    score = PilotEvaluation(
        ProbeSetup(),
        50,
        1 / 60,
        prescribed_material=False,
        require_stabilization=True,
        retained_opening_hold=True,
    )
    for tick in range(1, 401):
        withdrawing = tick > 205
        angle = 45 + rate * min(tick, 205) / 60
        if reclose and tick == 230:
            angle = 39
        x = -min(1.0, max(0, tick - 207) / 20) * retreat
        score.update(
            row(
                tick / 60,
                opening_angle_rad=np.deg2rad(angle),
                panel_normal=[1, 0, 0],
                tool_position=[x, 0, 0],
                door_speed_rad_s=0.0,
                actual_joint_speed_peak_rad_s=0.0,
                release_phase=withdrawing and intent,
                commanded_withdrawal=withdrawing,
                native_force_n=[0, 0] if tick > 210 else [1, 1],
                native_gap_m=[None, None] if tick > 210 else [0, 0],
                surface_separation_m=0.02 if withdrawing else 0.0,
            )
        )
    assert score.result()["task_success"] is expected


def test_free_coasting_cannot_supply_controlled_opening_or_hold():
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60)
    for tick in range(1, 211):
        score.update(
            row(
                tick / 60,
                opening_angle_rad=np.deg2rad(70),
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
            )
        )
    release(score)
    assert not score.result()["task_success"]
    assert score.result()["controlled_opening_deg"] == 0
    assert not score.result()["hold_valid"]


def test_frozen_stop_cannot_become_a_commanded_release():
    score = holding()
    release(score, learned=False)
    assert not score.result()["released"] and not score.result()["task_success"]


def test_one_native_gap_or_safety_violation_preserves_failure():
    score = holding()
    score.update(
        row(211 / 60, native_gap_m=[0.0, 0.0002], physical_violations=["forbidden_contact"])
    )
    assert score.last_row["loaded"] is False
    assert score.result()["contact_losses"] == 1
    assert score.result()["physical_violations"] == ["forbidden_contact"]
    with pytest.raises(ValueError, match="clock gap"):
        score.update(row(213 / 60))


def test_expected_unloading_may_follow_an_earlier_withdrawal_command():
    score = holding()
    score.update(row(211 / 60, commanded_withdrawal=True))
    for tick in range(212, 232):
        score.update(
            row(
                tick / 60,
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
                surface_separation_m=0.02,
                commanded_withdrawal=False,
            )
        )
    assert score.result()["released"] and score.result()["contact_losses"] == 0


def test_withdrawal_before_complete_hold_cannot_hide_later_contact_loss():
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60)
    for tick in range(1, 121):
        score.update(row(tick / 60, commanded_withdrawal=tick == 119))
    assert not score.release_attempted
    score.update(row(121 / 60, native_force_n=[0.0, 0.0], native_gap_m=[None, None]))
    assert score.result()["contact_losses"] == 1


def test_missing_native_feedback_is_explicitly_unavailable():
    score = holding()
    with pytest.raises(ValueError, match="two native"):
        score.update(row(211 / 60, native_force_n=[], native_gap_m=[]))


@pytest.mark.parametrize("learned_prefix", [0, 30])
def test_reference_cycle_uses_same_requirements_and_never_counts_as_learned_success(learned_prefix):
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60)
    for tick in range(1, 231):
        changed = dict(
            learned_command=tick <= learned_prefix, reference_command=tick > learned_prefix
        )
        if tick > 210:
            changed.update(
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
                commanded_withdrawal=True,
                applied_withdrawal_m=0.02,
                surface_separation_m=0.02,
            )
        score.update(row(tick / 60, **changed))
    result = score.result()
    assert result["reference_cycle_success"] == (learned_prefix == 0)
    assert result.get("mixed_cycle_success", False) == (learned_prefix > 0)
    assert result["learned_commands"] == learned_prefix
    assert result["reference_commands"] == 230 - learned_prefix
    assert not result["task_success"]


@pytest.mark.parametrize("reference", [False, True])
def test_ordinary_stabilization_has_same_physical_gate_for_reference_and_policy(reference):
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60, require_stabilization=True)
    for tick in range(1, 401):
        changed = dict(
            learned_command=not reference,
            reference_command=reference,
            door_speed_rad_s=0.0,
            actual_joint_speed_peak_rad_s=0.0,
            tool_position=[0.0, 0.0, 0.0],
        )
        if tick > 210:
            changed.update(
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
                commanded_withdrawal=True,
                surface_separation_m=0.02,
            )
        score.update(row(tick / 60, **changed))
    result = score.result()
    assert result["stabilized"]
    assert result["task_success"] is (not reference)
    assert result["reference_cycle_success"] is reference
    assert result["learned_commands"] == (0 if reference else 400)
    assert result["reference_commands"] == (400 if reference else 0)


@pytest.mark.parametrize("reference", [False, True])
def test_uncommanded_quiet_tail_cannot_supply_ordinary_stabilization(reference):
    score = PilotEvaluation(ProbeSetup(), 50.0, 1 / 60, require_stabilization=True)
    for tick in range(1, 401):
        changed = dict(
            learned_command=not reference and tick <= 230,
            reference_command=reference and tick <= 230,
            door_speed_rad_s=0.0,
            actual_joint_speed_peak_rad_s=0.0,
            tool_position=[0.0, 0.0, 0.0],
        )
        if tick > 210:
            changed.update(
                native_force_n=[0.0, 0.0],
                native_gap_m=[None, None],
                commanded_withdrawal=True,
                surface_separation_m=0.02,
            )
        score.update(row(tick / 60, **changed))
    result = score.result()
    assert result["released"]
    assert not result["stabilized"]
    assert not result["task_success"] and not result["reference_cycle_success"]


def test_safe_push_at_alternate_material_location_has_separate_functional_score():
    functional = PilotEvaluation(ProbeSetup(), 50, 1 / 60, prescribed_material=False)
    historical = PilotEvaluation(ProbeSetup(), 50, 1 / 60)
    for tick in range(1, 211):
        sample = row(tick / 60, material_error_m=0.07)
        for score in (functional, historical):
            score.update(sample)
    for score in (functional, historical):
        release(score)
    assert functional.result()["task_success"]
    assert not historical.result()["task_success"]


def test_continuing_to_push_above_reference_does_not_complete_a_functional_hold():
    score = PilotEvaluation(ProbeSetup(), 50, 1 / 60, prescribed_material=False)
    for tick in range(1, 211):
        score.update(row(tick / 60, opening_angle_rad=np.deg2rad(45 + tick / 60)))
    assert not score.result()["hold_valid"]
    for tick in range(211, 401):
        score.update(row(tick / 60, opening_angle_rad=np.deg2rad(48.5)))
    assert score.result()["hold_valid"]


def test_matching_reference_pair_checks_independent_starts_and_backend(tmp_path):
    import json

    from alexdoor_xas.qualification.pilot_reference import (
        matched_reference,
        require_matched_reference,
    )

    trial = dict(
        scope="independent_scoring_reference_trial",
        post_stop=dict(passed=True, duration_s=2.0),
        post_stop_diagnostic=dict(passed=True, duration_s=4.0),
        asset_id="train-door",
        case="nominal",
        passed=True,
        released=True,
        stabilized=True,
        safety_stop_passed=True,
        stop_reason="mechanical_stop",
        angle_deg=50,
        hold_angle_deg=50,
        joint_margin=0.1,
        peak_force_n=2.0,
        clearance_m=0.02,
    )
    a, b = (tmp_path / name for name in ("one", "two"))
    for i, path in enumerate((a, b)):
        path.mkdir()
        for name, value in {
            "report": trial,
            "runtime": dict(physics_profile="steel", device=f"gpu{i}"),
            "active-dynamics": {"mass": 25},
            "physical-case-start": dict(mode="reference-trial", wall_time=i),
        }.items():
            (path / f"{name}.json").write_text(json.dumps(value))
    reference = matched_reference(a, b)
    assert reference["theta_expert_d"] == 50
    (b / "report.json").write_text(
        json.dumps(dict(trial, scope="extended_hold_reference_diagnostic"))
    )
    with pytest.raises(ValueError, match="Incomplete independent reference trial"):
        matched_reference(a, b)
    (b / "report.json").write_text(json.dumps(trial))
    runtime = dict(
        physics_profile="steel",
        evaluation_tier="LIGHT",
        lighting={"scale": 0.9},
        geometry_clock="measured_processing_delay",
    )
    (a / "runtime.json").write_text(json.dumps(runtime))
    require_matched_reference(reference, a, "train-door")
    for path in (a, b):
        (path / "runtime.json").write_text(json.dumps(dict(runtime, evaluation_tier="POSE")))
        (path / "report.json").write_text(json.dumps(dict(trial, angle_deg=32, hold_angle_deg=32)))
    stress = matched_reference(a, b)
    assert (stress["status"], stress["theta_expert_d"]) == ("qualified", 32)
    require_matched_reference(stress, a, "train-door")
    (a / "runtime.json").write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="physical stress"):
        require_matched_reference(stress, a, "train-door")
    (b / "runtime.json").write_text('{"physics_profile":"physx"}')
    with pytest.raises(ValueError, match="conditions differ"):
        matched_reference(a, b)
    (b / "physical-case-start.json").write_bytes((a / "physical-case-start.json").read_bytes())
    with pytest.raises(ValueError, match="independent simulator starts"):
        matched_reference(a, b)
