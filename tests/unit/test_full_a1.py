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
