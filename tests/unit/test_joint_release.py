import json
from types import SimpleNamespace

import numpy as np
import pytest

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.joint_release import (
    JointRelease,
    WithdrawalFeedback,
    panel_basis,
    release_transport,
)


def test_withdrawal_paces_both_fingers_within_joint_rates():
    from scipy.spatial.transform import Rotation

    speed = np.array([-0.1, 0, 0, 0, 0, 0, 0])
    jac = np.eye(6, 7)
    feedback = WithdrawalFeedback(
        np.zeros(7),
        np.array([[0, -0.05, 0], [0, 0.05, 0]]),
        np.array([1, 0, 0]),
        0.0,
        np.full(7, 0.45),
    )
    target = np.eye(4)
    measured = np.eye(4)
    assert feedback.step_duration(0.02, speed, jac, target, measured) == 0.02
    # At identical origins, rotation alone places one measured finger ahead.
    measured[:3, :3] = Rotation.from_euler("z", 0.1).as_matrix()
    assert feedback.step_duration(0.02, speed, jac, target, measured) == pytest.approx(
        0.02 + 0.05 * np.sin(0.1) / 0.1
    )
    measured[0, 3] = -0.02
    assert feedback.step_duration(0.02, speed, jac, target, measured) == pytest.approx(0.09)
    feedback.velocity_forecast = np.array([-0.52, 0, 0, 0, 0, 0, 0])
    assert feedback.step_duration(0.02, speed, jac, target, measured) == pytest.approx(0.076)
    feedback.velocity_forecast *= -1
    assert feedback.step_duration(0.02, speed, jac, target, measured) == pytest.approx(0.09)
    # An inward learned velocity supplies no supported acceleration.
    assert feedback.step_duration(0.02, -speed, jac, target, measured) == 0.02


def test_preload_correction_requires_two_outward_motions_and_learned_progress():
    import torch

    def pose(x):
        matrix = np.eye(4)
        matrix[0, 3] = x
        return matrix

    def forward(qs, *, with_jacobian):
        assert not with_jacobian
        return torch.from_numpy(np.stack([pose(q[0]) for q in qs])), None

    chain = SimpleNamespace(
        array=np.asarray, forward=forward, limits=torch.tensor([[-1.0, 1.0]] * 7)
    )
    axis = np.array([-1.0, 0, 0, 0, 0, 0, 0])
    ack = np.zeros(7)
    step = axis * 0.001
    fb = WithdrawalFeedback(axis * 0.004, np.zeros((2, 3)), -axis[:3], 0, np.full(7, 0.45))

    def corrected(remaining=0.1):
        return fb.unload_preload(
            ack, step, 1 / 60, chain, (pose(0), pose(fb.measured_q[0])), axis, remaining
        )

    np.testing.assert_allclose(corrected(), axis * 0.005)
    np.testing.assert_array_equal(corrected(0.003), step)
    fb.velocity_forecast = axis * 0.80  # The governor leaves too little travel for clearance.
    np.testing.assert_array_equal(corrected(), step)
    fb.velocity_forecast = None
    fb.measured_q = axis * 0.0005  # The original step already withdraws.
    np.testing.assert_array_equal(corrected(), step)
    fb.measured_q = axis * 0.004
    chain.limits[0, 0] = -0.003  # A clipped target cannot withdraw from the measured fingers.
    np.testing.assert_array_equal(corrected(), step)
    fb.supported_preload = True
    np.testing.assert_allclose(corrected(), axis * 0.003)
    np.testing.assert_array_equal(corrected(0.002), step)
    chain.limits[0, 0] = -0.0005  # The alternative would remove less preload than nominal.
    np.testing.assert_array_equal(corrected(), step)


def test_release_continues_through_first_observed_clearance_and_holds_the_learned_endpoint(
    tmp_path,
):
    axis = [1.0, 0, 0, 0, 0, 0, 0]
    model = dict(
        joint_names=ARM_JOINTS,
        progress_axis=axis,
        progress_rad=[0, 0.5],
        target_velocity_rad_s=[axis, axis],
    )
    checkpoint = tmp_path / "release.json"
    checkpoint.write_text(json.dumps(model))
    policy = JointRelease(checkpoint)
    with pytest.raises(ValueError, match="panel-relative"):
        JointRelease(checkpoint, track_measured_fingers=True)
    ack = np.full(7, 0.2)
    contact = SimpleNamespace(status="contact", time_s=1.0)
    io = SimpleNamespace(
        dt=0.1,
        delivered_arm_target=lambda: ack,
        safety=SimpleNamespace(
            checks=SimpleNamespace(contact_monitor=SimpleNamespace(result=contact))
        ),
    )
    binding = SimpleNamespace(obs_dim=18, config={"visual_dims": (0, 0)})
    observation = SimpleNamespace(time_s=1.0, features=np.zeros(18))
    opening = SimpleNamespace(held=False, last_time=1.0, separated_at=None)
    assert policy.action(observation, opening, io, binding) is None
    probe = JointRelease(checkpoint, diagnostic_turn_deg=32)
    opening.turn_deg = 31
    assert probe.action(observation, opening, io, binding) is None
    opening.turn_deg = 32
    contact.status = "separated"
    assert probe.action(observation, opening, io, binding) is None
    contact.status = "contact"
    assert probe.action(observation, opening, io, binding) is not None
    assert not opening.held and policy.started_s is None
    opening.held = True
    np.testing.assert_allclose(
        policy.action(observation, opening, io, binding), ack + 0.1 * np.array(axis)
    )
    contact.status = "separated"
    opening.separated_at = 1.0
    ack[0] += 0.2
    np.testing.assert_allclose(
        policy.action(observation, opening, io, binding), ack + 0.1 * np.array(axis)
    )
    assert policy.park is None
    opening.separated_at = None
    ack[0] += 0.28
    park = ack + 0.02 * np.array(axis)
    np.testing.assert_allclose(policy.action(observation, opening, io, binding), park)
    assert policy.parked_s == observation.time_s
    ack[:] = 0.4
    observation.features[:7] = 0.3
    np.testing.assert_allclose(policy.action(observation, opening, io, binding), park - 0.3)
    contact.time_s = 0.99
    with pytest.raises(ValueError, match="current contact"):
        policy.action(observation, opening, io, binding)
    policy.reset()
    assert policy.park is None and policy.started_s is None


def test_observed_frame_preserves_taught_twist_and_acknowledged_progress(tmp_path):
    import torch

    reference = np.eye(6, 7)
    live = reference.copy()
    live[1, 1] = 0.5
    frame = panel_basis([0, 1, 0])
    transform = release_transport(reference, live, np.eye(3), frame)
    np.testing.assert_allclose(release_transport(live, live, frame, frame), np.eye(7))
    motion = np.arange(1.0, 8.0)
    linear, angular = np.split(live @ (transform @ motion), 2)
    np.testing.assert_allclose(np.r_[frame.T @ linear, frame.T @ angular], reference @ motion)
    assert (transform @ motion)[-1] == motion[-1]
    with pytest.raises(ValueError, match="Unsupported withdrawal"):
        release_transport(reference, np.zeros_like(live), np.eye(3), frame)

    axis = [-1.0, 0, 0, 0, 0, 0, 0]
    checkpoint = tmp_path / "framed.json"
    checkpoint.write_text(
        json.dumps(
            dict(
                joint_names=ARM_JOINTS,
                progress_axis=axis,
                progress_rad=[0, 0.2],
                target_velocity_rad_s=[axis, axis],
                withdrawal_reference=dict(
                    joint_position_rad=[0] * 7, frame_in_robot_base=np.eye(3).tolist()
                ),
            )
        )
    )
    policy = JointRelease(checkpoint)
    policy.live_frame = frame
    chain = SimpleNamespace(
        array=np.asarray, forward=lambda qs: (None, torch.from_numpy(np.stack((reference, live))))
    )
    policy.anchor = np.ones(7)
    first = policy.next_target(policy.anchor, 0.1, chain)
    np.testing.assert_allclose(first - policy.anchor, [0, -0.2, 0, 0, 0, 0, 0])
    # A clamped setter delivered half the command. Its progress must be replayable.
    halfway = (first + policy.anchor) / 2
    second = policy.next_target(halfway, 0.1, chain)
    assert policy.park is None
    np.testing.assert_allclose(policy.reference_travel @ policy.axis, 0.05)
    parked = policy.next_target(second, 0.1, chain)
    np.testing.assert_allclose(parked - policy.anchor, [0, -0.4, 0, 0, 0, 0, 0])
    policy.reset()
    assert policy.live_frame is None and policy.previous_ack is None

    # If the measured hand is far ahead at handoff, rate and path endpoint
    # still bound the feedback proposal on consecutive acknowledgments.
    policy.anchor = np.zeros(7)
    policy.live_frame = np.eye(3)

    def forward(qs):
        poses = np.tile(np.eye(4), (len(qs), 1, 1))
        poses[:, 0, 3] = qs[:, 0]
        return torch.from_numpy(poses), torch.from_numpy(np.stack([reference] * len(qs)))

    chain.forward = forward
    feedback = WithdrawalFeedback(
        np.array([-1.0, 0, 0, 0, 0, 0, 0]),
        np.zeros((2, 3)),
        np.array([1, 0, 0]),
        0,
        np.full(7, 1.5),
    )
    first = policy.next_target(policy.anchor, 0.1, chain, feedback)
    np.testing.assert_allclose(first, 0.15 * np.array(axis))
    end = policy.next_target(first, 0.1, chain, feedback)
    np.testing.assert_allclose(end, 0.2 * np.array(axis))
    np.testing.assert_array_equal(policy.park, end)

    # A clear frame can arrive while the arm is still executing its loaded retreat.
    from perception_helpers import local_inputs

    estimate, *_ = local_inputs()
    binding = SimpleNamespace(obs_dim=18, config={"visual_dims": (0, 0)})
    features = np.zeros(18)
    features[0] = -1.0
    observation = SimpleNamespace(time_s=1.0, features=features, estimate=estimate, generation=0)
    monitor = SimpleNamespace(
        result=SimpleNamespace(time_s=1.0, status="separated"), faces=[feedback.fingertips]
    )
    io = SimpleNamespace(
        dt=0.1,
        delivered_arm_target=lambda: np.zeros(7),
        calibration={"root_world": np.eye(4)},
        tool_fk=SimpleNamespace(chain=chain),
        env=SimpleNamespace(velocities=feedback.joint_rates),
        safety=SimpleNamespace(checks=SimpleNamespace(contact_monitor=monitor)),
    )
    for unloading, distance in [(True, 0.15), (False, 0.1)]:
        monitor.elastic_unloading = unloading
        policy = JointRelease(checkpoint, track_measured_fingers=True)
        policy.anchor = np.zeros(7)
        policy.live_frame = np.eye(3)
        row = policy.action(observation, SimpleNamespace(last_time=1.0), io, binding)
        np.testing.assert_allclose(row + features[:7], distance * np.array(axis))
