import numpy as np
from scripts.index_full_a1 import samples

from alexdoor_xas.dataset.full_a1 import HORIZON, inspection_depth, windows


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
    import pytest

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
    import pytest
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
    from scripts.train_full_a1 import GEOMETRY_VALIDATION, weights

    sources = []
    for door in ["D1", "D2"]:
        for scope in ("cycle", "push", "cycle", "cycle"):
            sources.append(dict(door=door, split="train", scope=scope, episode=str(len(sources))))
        sources[-1]["split"] = "validation"
        sources[-2]["episode"] = sorted(GEOMETRY_VALIDATION)[int(door[-1]) - 1]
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
