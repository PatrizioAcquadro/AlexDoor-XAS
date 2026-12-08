"""Essential numerical contracts; native qualification remains independent."""

import pytest
import torch

from alexdoor_xas.kinematics.posture import (
    coupled_margin_preference,
    joint_command_position_response,
    pace_position_tracking,
)


def test_loaded_tracking_paces_growing_deflection_and_preserves_coasting():
    class LinearChain:
        def forward(self, joints, *, with_jacobian):
            poses = torch.eye(4).repeat(len(joints), 1, 1)
            poses[:, :3, 3] = joints[:, :3]
            return poses, None

    chain = LinearChain()
    q = torch.zeros(7)
    previous = q.clone()
    previous[0] = 0.012
    request = previous.clone()
    request[0] += 0.001
    limits = torch.tensor([[-1.0, 1.0]]).repeat(7, 1)
    rates = torch.ones(7)
    parameters = (previous, request, limits, rates, 1 / 60, 0.013, 6)
    # The panel and loaded wrist advance together, preserving 12 mm of deflection.
    assert pace_position_tracking(chain, q, request - previous, *parameters) is request
    paced = pace_position_tracking(chain, q, q, *parameters)
    assert previous[0] < paced[0] <= previous[0] + (0.013 - previous[0]) / 6
    # If the measured wrist falls behind the previous target, recover inside the bound.
    receding = q.clone()
    receding[0] = -0.002
    recovered = pace_position_tracking(chain, q, receding, *parameters)
    assert (recovered - receding).norm() <= 0.013
    assert (recovered - previous).abs().max() <= 1 / 60
    # A past 2 mm prediction miss justifies reserving that much room when the
    # next observed wrist is otherwise forecast to remain at the same position.
    pair = torch.stack((q, receding))[None]
    with_reserve = pace_position_tracking(chain, q, q, *parameters, forecast_history=pair)
    assert with_reserve.norm() <= 0.011

    # The nominal moving target fits both endpoints. A larger advance assumes
    # the loaded wrist will move in the next tick and must be paced if it stalls.
    assert (
        pace_position_tracking(chain, q, request - previous, *parameters, allow_stalled_wrist=True)
        is request
    )
    ahead = request.clone()
    ahead[0] += 0.001
    bounded = pace_position_tracking(
        chain, q, ahead - previous, previous, ahead, *parameters[2:], allow_stalled_wrist=True
    )
    assert previous[0] < bounded[0] <= 0.013


def test_constrained_response_matches_one_step_momentum_with_passive_follower():
    # One driven coordinate and a passive mimic follower move together. The
    # native effective mass already includes motor armature; damping is distinct.
    mass = torch.diag(torch.tensor([2.0, 3.0], dtype=torch.float64))[None]
    basis = torch.ones(2, 1, dtype=torch.float64)
    response = joint_command_position_response(
        mass,
        basis,
        torch.tensor([0.0, 0.05], dtype=torch.float64),
        torch.tensor([40.0, 0.0], dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
        [0],
        0.1,
        1,
    )
    torch.testing.assert_close(
        response, torch.tensor([[[0.1**2 * 40 / (5 + 0.1 * 0.05)]]], dtype=torch.float64)
    )


def preference_inputs(dtype=torch.float64):
    jacobian = torch.eye(6, 7, dtype=dtype)[None]
    jacobian[0, 0, 6] = 1
    positions = torch.zeros(1, 7, dtype=dtype)
    positions[0, 0], positions[0, 6] = 0.8, -0.8
    previous = positions.clone()
    # These loaded target coordinates exceed measured support. They remain
    # valid actuator targets, and must not be clamped to empirical support.
    previous[0, 0], previous[0, 6] = 1.2, -1.2
    primary = previous.clone()
    primary[0, 1] += 0.001
    return dict(
        jacobian=jacobian,
        positions=positions,
        measured_velocity=torch.zeros_like(positions),
        primary_target=primary,
        previous_target=previous,
        limits=torch.tensor([[[-2.0, 2.0]] * 7], dtype=dtype),
        velocities=torch.ones_like(positions) * 0.45,
        dt=1 / 60,
        support=torch.tensor([[[-1.0, 1.0]] * 7], dtype=dtype),
        stopping_reserve=torch.ones_like(positions) * 0.01,
        position_response=torch.diag(
            torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=torch.float64)
        )[None],
        gain=2.0,
    )


def test_inward_preference_improves_coupled_faces_and_preserves_primary_and_loaded_targets():
    values = preference_inputs()
    snapshot = {key: value.clone() for key, value in values.items() if torch.is_tensor(value)}
    target, info = coupled_margin_preference(**values)
    repeated, _ = coupled_margin_preference(**values)
    assert torch.equal(target, repeated)
    assert all(torch.equal(values[key], value) for key, value in snapshot.items())
    assert target[0, 0] < values["primary_target"][0, 0]
    assert target[0, 6] > values["primary_target"][0, 6]
    assert target[0, 0] > 1 and target[0, 6] < -1
    assert info["score_after"][0] > info["score_before"][0]
    torch.testing.assert_close(
        values["jacobian"] @ (target - values["primary_target"]).unsqueeze(-1),
        torch.zeros(1, 6, 1, dtype=target.dtype),
        atol=1e-14,
        rtol=0,
    )
    assert bool(((target - values["previous_target"]).abs() <= 0.45 / 60).all())
    assert info["predicted_score_is_not_an_admission_gate"]


def test_negative_empirical_score_is_not_a_new_refusal_and_zero_gain_is_exact():
    values = preference_inputs()
    values["positions"][0, 0] = 1.01
    target, info = coupled_margin_preference(**values)
    assert info["score_before"][0] < 0 and torch.isfinite(target).all()
    values["gain"] = 0.0
    target, _ = coupled_margin_preference(**values)
    assert torch.equal(target, values["primary_target"])
    values["gain"] = float("nan")
    with pytest.raises(ValueError, match="gain_or_dt"):
        coupled_margin_preference(**values)


def test_existing_primary_float32_rate_representation_does_not_create_refusal():
    values = preference_inputs(torch.float32)
    upper = values["previous_target"] + values["velocities"] * values["dt"]
    values["primary_target"][0, 0] = torch.nextafter(upper[0, 0], torch.tensor(torch.inf))
    target, _ = coupled_margin_preference(**values)
    assert bool((target <= torch.maximum(upper, values["primary_target"])).all())
    lower = values["previous_target"] - values["velocities"] * values["dt"]
    assert bool((target >= torch.minimum(lower, values["primary_target"])).all())


def test_joint_target_projection_spends_only_the_redundant_coordinate():
    import numpy as np

    from alexdoor_xas.kinematics.posture import nullspace_target_in_box

    target = np.array([1.01, 0.3, 0.0])
    normal = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    lo, hi = -np.ones(3), np.ones(3)
    out = nullspace_target_in_box(target, normal, lo, hi)
    np.testing.assert_allclose(out, [1, 0.31, 0.0])
    assert np.isclose(out[:2].sum(), target[:2].sum())
    np.testing.assert_array_equal(nullspace_target_in_box(out, normal, lo, hi), out)
    # No redundant solution when the constrained axis cannot move.
    np.testing.assert_array_equal(
        nullspace_target_in_box(target, np.array([0.0, 1.0, 0.0]), lo, hi), target
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_loaded_setpoint_paces_reversals_and_allows_return_from_boundary(sign):
    import numpy as np

    from alexdoor_xas.kinematics.posture import loaded_setpoint_step_bounds

    # Loaded gripper-axis reversal, an axis already outside, and an interior axis.
    q = sign * np.array([0.67944, 0.70, 0.15])
    previous = sign * np.array([0.67961, 0.69, 0.15])
    bound = np.full(3, 0.68233)
    lo, hi = loaded_setpoint_step_bounds(q, previous, -bound, bound, 6)
    outward = previous + sign * np.array([0.00265, 0.002, 0.002])
    applied = np.clip(outward, lo, hi)
    np.testing.assert_allclose(sign * (applied - previous), [(0.68233 - 0.67961) / 6, 0, 0.002])
    inward = previous - sign * 0.002
    np.testing.assert_array_equal(np.clip(inward, lo, hi), inward)


@pytest.mark.parametrize("sign", [-1, 1])
def test_loaded_setpoint_recovers_encoder_drift_without_overriding_a_return(sign):
    import numpy as np

    from alexdoor_xas.kinematics.posture import loaded_setpoint_step_bounds

    q = sign * np.array([1.012, 1.012, 1.012, 1.18, 0.90, 1.012])
    projected = sign * np.array([1.014, 1.006, 0.99, 1.18, 0.93, 1.013])
    previous = sign * np.array([0.98, 0.98, 0.98, 0.98, 0.90, -1.0])
    lo, hi = loaded_setpoint_step_bounds(
        q, previous, -1.0, 1.0, 6, projected_position=projected, max_step=0.008
    )
    assert np.all(lo <= hi)
    held = np.clip(previous, lo, hi)
    # Full, partial and already-complete measured return; slew cap; interior;
    # opposite setpoint boundary with no more inward command travel.
    np.testing.assert_allclose(sign * (held - previous), [-0.002, -0.001, 0, -0.008, 0, 0])
    inward = previous[:2] - sign * 0.006
    np.testing.assert_array_equal(np.clip(inward, lo[:2], hi[:2]), inward)


@pytest.mark.parametrize("sign", [-1, 1])
def test_paced_pose_compensation_uses_only_free_joint_travel(sign):
    from types import SimpleNamespace

    import numpy as np

    from alexdoor_xas.kinematics.posture import compensate_paced_pose

    setup = SimpleNamespace(position_tolerance=0.01, orientation_tolerance=0.08, ik_damping=0.01)
    target = sign * np.array([0.03, 0.01, 0.0, 0.0])
    paced = sign * np.array([0.01, 0.01, 0.0, 0.0])
    jac = np.zeros((6, 4))
    jac[0] = [0.1, 0.1, 0, 0.1]
    jac[4] = [1, 0, 1, 0]
    box = np.array([0.01, 0.01, 0.015, 0.0])
    out = compensate_paced_pose(target, paced, -box, box, jac, setup)
    assert out[0] == paced[0] and out[3] == 0 and np.all(np.abs(out) <= box + 1e-12)
    # The free wrist can recover only part of the rotation. The constrained
    # joint, locked axis and axes near a forecast boundary remain bounded.
    assert 0 < sign * out[2] <= 0.015
    err = jac @ (out - target)
    assert abs(err[4]) < abs((jac @ (paced - target))[4])
    np.testing.assert_array_equal(compensate_paced_pose(paced, paced, -box, box, jac, setup), paced)
    np.testing.assert_array_equal(
        compensate_paced_pose(target, paced, paced, paced, jac, setup), paced
    )


def test_loaded_compensation_recovers_tilt_before_roll_with_two_joints_paced():
    from types import SimpleNamespace

    import numpy as np

    from alexdoor_xas.kinematics.posture import compensate_paced_pose

    setup = SimpleNamespace(position_tolerance=0.01, orientation_tolerance=0.08, ik_damping=0.001)
    target = np.array([0.01, -0.01, 0.0])
    paced = np.zeros(3)
    # The remaining joint can replace the lost tilt, at the cost of roll.
    jac = np.zeros((6, 3))
    jac[3] = [0, 0, 1]
    jac[4] = [1, -1, 1]
    bounds = np.array([0, 0, 0.03])
    old = compensate_paced_pose(target, paced, -bounds, bounds, jac, setup)
    new = compensate_paced_pose(
        target,
        paced,
        -bounds,
        bounds,
        jac,
        setup,
        pad=(np.zeros(3), np.array([1.0, 0.0, 0.0])),
    )
    assert abs((jac @ (new - target))[4]) < abs((jac @ (old - target))[4]) / 10
    np.testing.assert_array_equal(new[:2], paced[:2])
    assert np.max(np.abs(new) - bounds) <= 0
