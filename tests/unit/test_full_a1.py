import json

import numpy as np
import pytest
from scripts.index_full_a1 import VALIDATION, samples, unique_sources

from alexdoor_xas.dataset.full_a1 import HORIZON, distillation_episode, inspection_depth, windows


def test_exclude_learner_and_internal_holes_but_keep_real_tail():
    mask = np.array([False, True, True, True, False, True, True])
    np.testing.assert_array_equal(windows(mask, 3), [1, 5, 6])


def test_transition_chunk_uses_only_past_sensors_and_previous_ack():
    n = HORIZON + 3
    q = np.arange(n * 7, dtype=float).reshape(n, 7) / 100
    target = q + 0.001
    stage = np.where(np.arange(n) < 6, 1, 2)
    data = dict(
        q=q,
        dq=q * 0,
        target=target,
        delta=target - q,
        mask=np.arange(n) > 0,
        depth=np.ones(60),
        stage=stage,
    )
    rows, x, y, pad, _, crossing = samples(data)
    assert rows[0] == 1 and crossing[0] and not pad[0].any()
    np.testing.assert_allclose(x[0, 14:21] + y[0, 0], target[1] - q[1], atol=1e-7)
    assert pad[-1].sum() == HORIZON - 1
    data["target"][1:] += 0.1
    data["q"][2:] -= 0.2
    data["delta"] = data["target"] - data["q"]
    data["stage"][:] = 4
    later = samples(data)
    np.testing.assert_array_equal(x[0], later[1][0])
    assert not np.array_equal(y[0], later[2][0])


def test_inspection_ignores_invalid_depth():
    depth = np.ones((600, 960, 1))
    depth[::2] = np.nan
    np.testing.assert_allclose(inspection_depth(depth, np.isfinite(depth)), 1)


def test_deployed_history_rejects_clock_and_reset_boundaries():

    from alexdoor_xas.policies.act.full_a1 import FullTaskHistory

    history = FullTaskHistory(25.0)
    sensor = dict(joint_position=np.zeros(9), joint_velocity=np.zeros(9), time_s=0.0)
    history.append(sensor, 1)
    with pytest.raises(ValueError, match="Discontinuous"):
        history.append(dict(sensor, time_s=1 / 60), 2)
    with pytest.raises(ValueError, match="Discontinuous"):
        history.append(dict(sensor, time_s=2 / 60), 1)
    history.reset()
    history.append(sensor, 2)
    with pytest.raises(ValueError, match="Missing"):
        history.snapshot(0, 2, np.zeros(7))


def test_context_uses_only_observed_geometry_and_does_not_promote_takeovers():
    from scripts.context_full_a1 import context

    from alexdoor_xas.policies.act.full_a1 import FullTaskHistory

    first = 250
    n = first + HORIZON + 2
    q = np.zeros((n, 7))
    q[first + 1 :, 2] = 0.002
    data = dict(q=q, mask=np.arange(n) >= first, stage=np.where(np.arange(n) < first, 5, 0))
    samples = np.zeros((n - first, 10))
    samples[:, 0] = np.arange(first, n)
    samples[:, 1] = np.linspace(0.2, 0.1, n - first)
    samples[:, 4] = samples[:, 7] = 1
    extra, start = context(data, samples)
    assert np.flatnonzero(start).tolist() == [0]
    history = FullTaskHistory(0.0)
    for i in range(first + 2):
        sensor = dict(joint_position=q[i], joint_velocity=np.zeros(7), time_s=i / 60)
        if i == 0:
            sensor.update(depth_m=np.ones((600, 960, 1)), valid_depth=np.ones((600, 960, 1), bool))
        history.append(sensor, 1)
        if i >= first:
            obs = history.snapshot(i / 60, 1, q[i - 1], samples[i - first, 1:])["obs"]["measured"]
            np.testing.assert_allclose(obs[109:], extra[i - first], atol=1e-7)
    assert extra[1, 1] == pytest.approx(0.2) and extra[1, 4] < 0.2
    data["stage"][first - 1] = -1
    assert not context(data, samples)[1].any()
    assert not context(data, [])[0][:, -1].any()
    with pytest.raises(ValueError, match="Missing measured"):
        context(data, samples[:-1])


def test_full_sampling_excludes_whole_holdouts_and_increases_real_starts():
    from alexdoor_xas.policies.act.full_a1_training import GEOMETRY_VALIDATION, weights

    sources = []
    for door in ["D1", "D2"]:
        for scope in ("cycle", "push", "cycle", "cycle"):
            sources.append(dict(door=door, split="train", scope=scope, episode=str(len(sources))))
        sources[-1]["split"] = "validation"
        if door == "D1":
            sources[-2]["episode"] = sorted(GEOMETRY_VALIDATION)[0]
        else:
            sources[-2]["copies"] = [[sorted(GEOMETRY_VALIDATION)[1], "renamed.npz"]]
    n = 100
    idx = np.repeat(np.arange(len(sources)), n)
    step = np.arange(len(idx)) % n
    data = dict(source=idx, stage=(step >= 50).astype(int), crossing=step == 49)
    start = (step == 0) & (idx % 4 != 1)
    w, doors = weights(sources, data, start, np.ones(len(idx), bool))
    for door in ("D1", "D2"):
        np.testing.assert_allclose(w[doors == door].sum(), 1.0)
    assert np.all(w[idx % 4 >= 2] == 0) and np.all(w[idx % 4 < 2] > 0)
    assert w[0] > w[1] > w[20] and w[n] == w[n + 1] == w[n + 20]


def test_calibrated_setpoint_limits_do_not_force_or_prevent_recovery():
    from alexdoor_xas.policies.act.full_a1 import limit_setpoint

    q = np.array([1.0, -1.0, 1.2, -1.2, 1.2, -1.2, 0.0])
    previous = q.copy()
    req = np.array([0.01, -0.01, 0.01, -0.01, -0.02, 0.02, 0.03])
    bounds = (-np.ones(7), np.ones(7))
    np.testing.assert_allclose(
        limit_setpoint(req, q, previous, bounds), [0.0, 0.0, 0.0, 0.0, -0.02, 0.02, 0.03]
    )
    q[0] = 0.995
    assert np.isclose(limit_setpoint(req[None], q, previous, bounds)[0, 0], 0.005)


def test_autonomous_distillation_covers_all_receipts_without_handoff_or_future_features():

    first = 250
    n = first + HORIZON + 2
    u = np.arange(n * 7, dtype=float).reshape(n, 7) / 1000
    data = dict(
        q=u - 0.002,
        dq=u * 0,
        target=u.copy(),
        first=first,
        depth=np.ones(60),
        pose=np.ones((n - first, 9)),
    )
    x, y, pad = distillation_episode(data)
    assert len(x) == n - first and not pad[0].any() and pad[-1].sum() == HORIZON - 1
    np.testing.assert_allclose(x[:, 14:21] + y[:, 0], u[first:] - data["q"][first:], atol=1e-8)
    data["target"][first:] += 0.1
    data["pose"][1:] += 1.0
    data["q"][first + 1 :] += 0.5
    later, new_labels, _ = distillation_episode(data)
    np.testing.assert_array_equal(x[0], later[0])
    assert not np.array_equal(y[0], new_labels[0])


def test_distillation_excludes_comparators_mixed_control_and_incomplete_runs():
    from scripts.prepare_full_a1_distillation import COMPARATORS, admitted

    meta = dict(
        episode_id="autonomous",
        asset_id="door-2738468b94d74c5f",
        split="train",
        purpose="learned_rollout_evaluation",
        action_space="A1_joint_delta",
        physics_profile="newton_steel_native",
        geometry_clock="synchronous_simulation",
        full_task_eligible=True,
        intermediate_state=None,
        control_dt=1 / 60,
    )
    report = dict(
        physical_evaluation=dict(reference_commands=0, physical_violations=[]),
        coasting_finish=dict(physical=True, sensor_complete=True, passed=True),
        post_stop=dict(passed=True),
        post_stop_diagnostic=dict(passed=True),
        runner=dict(reason="observed_task_complete"),
        sensor_teacher=False,
        reference_commands=0,
        reference_prefix_commands=None,
    )
    assert admitted(meta, report)
    for name in COMPARATORS:
        assert not admitted(dict(meta, episode_id=name), report)
    for change in (
        dict(split="development"),
        dict(reference_prefix_commands=1),
        dict(intermediate_state="loaded"),
    ):
        assert not admitted(dict(meta, **change), report)
    for change in (
        dict(sensor_teacher=True),
        dict(reference_commands=1),
        dict(post_stop_diagnostic={"passed": False}),
        dict(coasting_finish={"physical": False}),
    ):
        assert not admitted(meta, dict(report, **change))


def test_perturbed_receipt_returns_over_chunk_and_keeps_padding_masked():
    import torch
    from scripts.distill_full_a1 import disturbed

    from alexdoor_xas.policies.act.full_a1 import feedback_input

    x = torch.zeros(2, 123)
    x[:, 14:21] = 0.001
    y = torch.zeros(2, HORIZON, 7)
    pad = torch.zeros(2, HORIZON, dtype=torch.bool)
    pad[1, 2:] = True
    offset = torch.full((2, 7), 0.004)
    obs, labels = disturbed(x, y, pad, offset)
    torch.testing.assert_close(obs[:, 14:21], x[:, 14:21])
    torch.testing.assert_close(offset[0] + labels[0].sum(0), torch.zeros(7))
    assert not labels[pad].any()
    same_ack = obs.clone()
    same_ack[:, :7] += 0.0002
    same_ack[:, 14:21] -= 0.0002

    def code(value):
        return feedback_input(value, torch.zeros(123), torch.ones(123))[:, 123:]

    torch.testing.assert_close(code(obs), code(same_ack))
    assert not torch.equal(code(obs), code(x))


def test_posture_uses_receipt_initial_patch_and_live_normal_only():
    import torch

    from alexdoor_xas.policies.act.posture import posture_query

    obs = torch.arange(123, dtype=torch.float32) / 100
    query = posture_query(obs)
    torch.testing.assert_close(query[:7], obs[:7] + obs[14:21])
    torch.testing.assert_close(query[7:10], 0.3 * obs[110:113])
    torch.testing.assert_close(query[10:], 0.08 * obs[116:119])
    obs[:7] += 0.002
    obs[14:21] -= 0.002
    for region in (slice(7, 14), slice(21, 110), slice(113, 116), slice(119, None)):
        obs[region] = torch.nan
    torch.testing.assert_close(posture_query(obs), query)


def test_posture_neighborhood_has_no_recording_order_or_common_distance_bias():
    import torch

    from alexdoor_xas.policies.act.posture import neighborhood

    keys = torch.zeros(32, 13)
    keys[:, 0] = torch.arange(32) * 0.001
    query = torch.zeros(1, 13)
    query[:, 0] = 0.0113
    idx, weights = neighborhood(query, keys)
    torch.testing.assert_close(weights.sum(1), torch.ones(1))
    assert idx[0, 0] == 11
    query[:, 9] += 0.005
    other, shifted = neighborhood(query, keys.flip(0))
    torch.testing.assert_close(keys[idx], keys.flip(0)[other])
    torch.testing.assert_close(weights, shifted)


def test_each_queued_increment_rebases_on_actual_receipt_and_reset_discards_tail():
    from collections import deque

    from alexdoor_xas.policies.act.full_a1 import FullTaskACT, FullTaskHistory

    actor = FullTaskACT.__new__(FullTaskACT)
    actor.pressure = None
    actor.recovery = None
    actor.withdrawal_feedback = False
    actor.force_history = deque([0.4])
    actor.history = FullTaskHistory(25.0)
    actor.pending = deque(np.full(7, value) for value in (0.003, -0.001, 0.002))
    x = np.zeros(123)
    snapshot = {"obs": {"measured": x}}
    for receipt, measured, change in [(0.1, 0.098, 0.003), (0.102, 0.101, -0.001)]:
        x[:7] = measured
        x[14:21] = receipt - measured
        np.testing.assert_allclose(measured + actor.predict(snapshot), receipt + change)
    actor.reset()
    assert not actor.pending and not actor.force_history


def test_load_feedback_tracks_surface_without_changing_tangent_or_free_motion():
    from alexdoor_xas.dataset.full_a1 import DT
    from alexdoor_xas.policies.act.posture import pressure_feedback

    axis = np.array([0.5, 0, 0, 0, 0, 0, 0])
    inc = np.full(7, 0.0002)
    velocity = inc / DT
    for demand, measured, lower in [(0.3, 0.3, 0.1), (0.3, 0.0, 0.0), (0.0, 0.8, 0.1)]:
        np.testing.assert_allclose(
            pressure_feedback(inc, axis, velocity, demand, measured, lower), inc
        )
    velocity[0] += 0.002
    follow = pressure_feedback(inc, axis, velocity, 0.3, 0.3, 0.1)
    np.testing.assert_allclose(follow, velocity * DT)
    for f, sign in [(0.1, 1), (0.8, -1), (9.0, -1)]:
        action = pressure_feedback(inc, axis, velocity, 0.3, f, 0.1)
        np.testing.assert_array_equal(action[1:], inc[1:])
        assert sign * (axis @ (action - follow)) > 0
        assert abs(axis @ (action - inc)) <= 0.006 * DT + 1e-12


def test_pressure_reading_must_match_encoder_clock():
    from types import SimpleNamespace

    from alexdoor_xas.policies.act.full_a1 import FullTaskACT

    actor = FullTaskACT.__new__(FullTaskACT)
    snapshot = {"decision_time_s": 12.0, "obs": {}}
    actor.withdrawal_feedback = False
    sample = SimpleNamespace(time_s=12.0, interval_normal_estimate_n=0.4, normal_force_lower_n=0.25)
    actor.load_observation(snapshot, sample)
    np.testing.assert_allclose(snapshot["obs"]["load"], [0.4, 0.25])
    sample.time_s += 1 / 60
    with pytest.raises(ValueError, match="current pressure"):
        actor.load_observation(snapshot, sample)


def test_falling_support_only_releases_braking_on_the_learned_advance():
    from alexdoor_xas.policies.act.posture import falling_load_relief, pressure_feedback

    config = dict(window_s=0.1, preload_n=0.1, contact_on_n=0.03)
    for history in ((0.2,), (0.2, 0.21, 0.05), (0.12, 0.11, 0.12), (0.3, 0.28, 0.27)):
        assert falling_load_relief(history, 0.3, 0.2, **config) == 0
    for lower, expected in ((0.01, 0), (0.17, 1)):
        assert falling_load_relief((0.2, 0.15, 0.10), 0.3, lower, **config) == expected
    axis = np.array([0.5, 0, 0, 0, 0, 0, 0])
    inc = np.full(7, 0.0004)

    def trim(step, weight):
        return pressure_feedback(step, axis, np.zeros(7), 0.3, 0.1, 0.17, relief=weight)

    np.testing.assert_array_equal(trim(inc, 1.0), inc)
    assert trim(inc, 0)[0] < trim(inc, 0.5)[0] < inc[0]
    np.testing.assert_array_equal(trim(-inc, 1.0), trim(-inc, 0.0))


def test_unloaded_start_needs_no_contact_receipt_but_pressure_demand_does():
    from collections import deque

    from alexdoor_xas.policies.act.full_a1 import FullTaskACT

    actor = FullTaskACT.__new__(FullTaskACT)
    actor.pressure = np.array([0.0])
    actor.recovery = None
    actor.withdrawal_feedback = False
    actor.pending = deque([np.full(7, 0.001), np.full(7, 0.002)])
    snapshot = {"obs": {"measured": np.zeros(123)}}
    actor.load_observation(snapshot, None)
    actor.demand = 0.0
    np.testing.assert_allclose(actor.predict(snapshot), 0.001)
    actor.demand = 0.3
    with pytest.raises(ValueError, match="current pressure"):
        actor.predict(snapshot)


def test_release_removes_preload_only_for_planned_reversal():
    from alexdoor_xas.policies.act.posture import release_preload

    axis = np.array([0.5, 0, 0, 0, 0, 0, 0])
    elastic = np.array([0.002, 0.001, 0, 0, 0, 0, 0])
    retreat = -0.25 * elastic
    for inc, plan in [(elastic, -elastic), (retreat, elastic)]:
        correction, fraction = release_preload(inc, plan, elastic, axis)
        np.testing.assert_array_equal(correction, inc)
        assert fraction == 0
    for plan, expected in [(retreat, 0.25), (-2 * elastic, 1.0)]:
        correction, fraction = release_preload(retreat, plan, elastic, axis)
        assert fraction == expected
        np.testing.assert_allclose(correction, retreat - expected * elastic)
    np.testing.assert_array_equal(release_preload(retreat, -elastic, -elastic, axis)[0], retreat)


def test_withdrawal_lag_correction_respects_the_learned_stroke_and_encoder_direction():
    from alexdoor_xas.policies.act.posture import compensate_withdrawal_lag

    axis = np.array([0.5, 0, 0, 0, 0, 0, 0])
    offset = np.array([0.003, 0.012, 0, 0, 0, 0, 0])
    row = np.array([-0.002, 0.01, 0, 0, 0, 0, 0])
    for plan, expected in [(row, -0.004), (2 * row, -0.005 - 0.002 / 60)]:
        result = compensate_withdrawal_lag(row, plan, offset, row, axis)
        np.testing.assert_allclose(result[0], expected)
        np.testing.assert_array_equal(result[1:], row[1:])
    for values in [
        (-row, row, offset, row),
        (row, -row, offset, row),
        (row, row, -offset, row),
        (row, row, offset, -row),
    ]:
        np.testing.assert_array_equal(compensate_withdrawal_lag(*values, axis), values[0])


def test_patch_prior_respects_distant_measurement_and_unordered_training_starts():
    import torch
    from scripts.fit_act_start import patch_bandwidth

    from alexdoor_xas.policies.act.posture import denoise_patch

    points = torch.zeros(6, 3)
    points[-1, 1] = 0.03
    width = torch.tensor(0.025)
    assert denoise_patch(points[-1], points, width)[1] < 0.015
    far = torch.ones(3)
    torch.testing.assert_close(denoise_patch(far, points, width), far)
    torch.testing.assert_close(
        denoise_patch(points, points, width), denoise_patch(points, points.flip(0), width)
    )
    # Independent inspection setups do not inflate the within-view variance.
    depth = np.array([[0], [0], [1], [1]])
    pos = np.array([[0, -0.01, 0], [0, 0.01, 0], [0, 0.99, 0], [0, 1.01, 0]])
    np.testing.assert_allclose(patch_bandwidth(depth, pos), np.sqrt(2) * 0.01)


def test_live_act_features_exclude_future_labels_and_unrelated_observations():
    import torch

    from alexdoor_xas.policies.act.posture import contact_features

    obs = torch.zeros(123)
    for field in (slice(0, 7), slice(21, 113), slice(116, 119), slice(122, None)):
        obs[field] = torch.nan
    live = contact_features(obs, torch.tensor(0.35))
    assert live.shape == (21,) and torch.isfinite(live).all()
    assert live[-1] == 0.35


@pytest.mark.parametrize("derived", [False, True])
def test_renamed_recording_cannot_hide_reserved_episode_or_parent(tmp_path, derived):
    from alexdoor_xas.dataset.full_a1 import DOORS

    name = "act-a1-complete-cycle-20261026-D1-V:uuid"
    assert name.split(":")[0] in VALIDATION
    a = np.arange(7)
    np.savez(tmp_path / "source.npz", q=a, dq=a, target=a, depth=a, mask=a, stage=a)
    copy = dict(
        episode="mirror",
        parent=None,
        file="source.npz",
        asset=next(iter(DOORS)),
        door="D1",
        robot={},
    )
    original = dict(copy, episode="child" if derived else name, parent=name if derived else None)
    audit = tmp_path / "audit.jsonl"
    for records in ((copy, original), (original, copy)):
        audit.write_text("\n".join(map(json.dumps, records)))
        sources, _ = unique_sources([audit])
        (only,) = sources.values()
        assert only["split"] == "validation" and len(only["copies"]) == 1


def test_distillation_requires_both_training_doors_and_excludes_holdouts(tmp_path):
    from alexdoor_xas.dataset.full_a1 import (
        DISTILLATION_HOLDOUT,
        DOORS,
        LAGS,
        load_distillation_data,
    )

    def donor(name, door, position):
        q = np.full((max(LAGS) + 48, 7), position, dtype=float)
        asset = next(asset for asset, label in DOORS.items() if label == door)
        np.savez(
            tmp_path / f"{name}.npz",
            robot="{}",
            asset=asset,
            q=q,
            dq=q * 0,
            target=q,
            depth=np.ones(60),
            pose=np.ones((48, 9)),
            first=max(LAGS),
        )

    for i, name in enumerate(sorted(DISTILLATION_HOLDOUT)):
        donor(name, "D1" if "-d1-" in name else "D2", i)
    for i, door in enumerate(("D1", "D2")):
        with pytest.raises(ValueError, match=f"Missing training donors for {door}"):
            load_distillation_data(tmp_path, {})
        donor(f"train-{door}", door, 10 + i)
    sources, _, _, _, src, _, weights = load_distillation_data(tmp_path, {})
    for i, r in enumerate(sources):
        mass = weights[src == i].sum()
        assert mass == pytest.approx(0 if r["split"] == "validation" else 0.5)


def test_paired_review_preserves_missing_cases_failures_and_recognition_changes():
    from scripts.compare_full_a1 import paired_summary

    missed = dict(physical=True, recognized=False)
    passed = dict(physical=True, recognized=True)
    failed = dict(physical=False, recognized=False)
    reference = {
        case: dict(host="baseline", revision13=score)
        for case, score in (("one", missed), ("two", passed), ("three", passed))
    }
    rows = [("one", passed), ("two", failed)]
    result = paired_summary(reference, rows)
    assert result["paired"] == 2 and result["missing"] == ["three"]
    assert result["scope"] == "partial"
    assert result["totals"]["physical"] == dict(revision13=2, candidate=1)
    assert result["totals"]["recognized"] == dict(revision13=1, candidate=1)
    assert result["changes"] == {
        "physical": {"two": "lost"},
        "recognized": {"one": "gained", "two": "lost"},
    }
    with pytest.raises(ValueError, match="Duplicate"):
        paired_summary(reference, rows + rows)
