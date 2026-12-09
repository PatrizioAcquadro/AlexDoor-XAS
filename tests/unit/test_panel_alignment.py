import numpy as np
import pytest

from alexdoor_xas.policies.panel_alignment import aligned_joint_target, lagging_yaw_step


@pytest.mark.parametrize("direction", [-1, 1])
def test_panel_following_only_uses_excess_receding_yaw(direction):
    up = np.array([0.0, 0, 1])
    # A pitched wrist in a rotated base still compares horizontal headings.
    angle = 0.8
    wrist = np.array([np.cos(angle) * np.cos(0.08), np.sin(angle) * np.cos(0.08), np.sin(0.08)])

    def request(lag, step=0.02):
        yaw = angle + direction * lag
        normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        return lagging_yaw_step(direction * step, wrist, normal, up, 0.1)

    assert request(0.04) == 0
    assert request(0.05) == pytest.approx(0)
    assert request(0.055) == pytest.approx(direction * 0.005)
    assert request(0.09) == pytest.approx(direction * 0.02)
    assert request(-0.09) == 0
    assert request(0.09, 0) == 0


def test_alignment_preserves_translation_and_spin_within_joint_rate_limits():
    jac = np.eye(6, 7)
    target = np.zeros(7)
    axis = np.array([1.0, 0.0, 0.0])
    normal = np.array([np.cos(0.1), np.sin(0.1), 0.0])
    limit = np.full(7, 0.01)
    corrected = aligned_joint_target(target, jac, axis, axis, normal, 0.02, 0.05, -limit, limit)
    np.testing.assert_allclose(corrected, [0, 0, 0, 0, 0, 0.01, 0])
    np.testing.assert_array_equal(
        aligned_joint_target(target, jac, axis, axis, normal, 0.11, 0.05, -limit, limit), target
    )
    # The learner already reduced the resolved tilt faster than the servo requests.
    prior = np.array([np.cos(-0.1), np.sin(-0.1), 0.0])
    np.testing.assert_array_equal(
        aligned_joint_target(target, jac, axis, prior, normal, 0.02, 0.05, -limit, limit), target
    )


def test_alignment_leaves_distant_or_unobserved_approach_to_the_learner():
    from types import SimpleNamespace

    from alexdoor_xas.policies.panel_alignment import PanelAlignment

    setup = SimpleNamespace(angular_speed=0.02, orientation_tolerance=np.deg2rad(5.0))
    observation = SimpleNamespace(time_s=11.0)
    monitor = SimpleNamespace(result=None, config=SimpleNamespace(max_seek_travel_m=0.03))
    io = SimpleNamespace(
        calibration={"root_world": np.eye(4)},
        dt=1 / 60,
        env=SimpleNamespace(velocities=np.ones(7), limits=np.tile([-2.0, 2.0], (7, 1))),
        safety=SimpleNamespace(checks=SimpleNamespace(contact_monitor=monitor)),
    )
    align = PanelAlignment(io, setup)
    row = np.zeros(7)
    assert align(observation, row) is row
    monitor.result = SimpleNamespace(
        status="separated", time_s=11.0, finger_separation_intervals_m=[(0.05, 0.06)] * 2
    )
    assert align(observation, row) is row
    monitor.result.time_s = 10.0
    monitor.result.status = "contact"
    assert align(observation, row) is row
    monitor.result.time_s = observation.time_s
    monitor.result.status = "seeking"
    monitor.result.finger_separation_intervals_m = [(-0.01, 0.02)] * 2
    contact_only = PanelAlignment(io, setup, contact_only=True)
    assert contact_only(observation, row) is row
    monitor.result.status = "contact"
    hold_only = PanelAlignment(io, setup, opening=SimpleNamespace(hold=[]))
    assert hold_only(observation, row) is row


def test_seek_keeps_normal_advance_and_roll_and_allows_outward_escape():
    jac = np.eye(6, 7)
    axis = np.array([1.0, 0.0, 0.0])
    lo, hi = -np.ones(7), np.ones(7)
    target = np.array([0.005, 0.003, -0.001, 0.01, 0, 0, 0])
    adjusted = aligned_joint_target(target, jac, axis, axis, axis, 0, 0.1, lo, hi, target[:3])
    np.testing.assert_allclose(adjusted, [0.005, 0, 0, 0.01, 0, 0, 0])
    target[0] *= -1
    np.testing.assert_array_equal(
        aligned_joint_target(target, jac, axis, axis, axis, 0, 0.1, lo, hi, target[:3]), target
    )


def test_loaded_wrist_turn_preserves_tip_velocity_across_pad_sides_and_rate_limits():
    jac = np.eye(6, 7)
    target = np.zeros(7)
    axis = np.array([1.0, 0, 0])
    normal = np.array([np.cos(0.1), np.sin(0.1), 0.0])
    for side in (-1, 1):
        lever = np.array([0.002, side * 0.025, 0.01])
        for limit in (0.003, 1.0):
            hi = np.full(7, limit)
            q = aligned_joint_target(
                target, jac, axis, axis, normal, 0, 0.02, -hi, hi, contact_lever=lever
            )
            twist = jac @ q
            assert twist[5] > 0 and np.max(np.abs(q)) <= limit + 1e-12
            np.testing.assert_allclose(twist[:3] + np.cross(twist[3:], lever), 0, atol=1e-12)


def test_paced_wrist_uses_redundancy_when_one_turning_joint_is_at_its_limit():
    jac = np.eye(6, 7)
    jac[5, 6] = 1
    target = np.zeros(7)
    axis = np.array([1.0, 0, 0])
    normal = np.array([np.cos(0.1), np.sin(0.1), 0])
    lo, hi = -np.ones(7), np.ones(7)
    hi[5] = 0
    args = (target, jac, axis, axis, normal, 0, 0.01, lo, hi)
    np.testing.assert_allclose(aligned_joint_target(*args), target)
    lever = np.array([0.004, 0.018, 0.0])
    out = aligned_joint_target(*args, contact_lever=lever, redistribute=True)
    v, omega = np.split(jac @ out, 2)
    np.testing.assert_allclose(omega, [0, 0, 0.01], atol=1e-12)
    np.testing.assert_allclose(v + np.cross(omega, lever), 0, atol=1e-12)
    assert np.all((lo <= out) & (out <= hi))
    hi[6] = 0
    np.testing.assert_allclose(aligned_joint_target(*args, redistribute=True), target)


def test_loaded_wrist_uses_remaining_alignment_budget_only_for_a_resolving_camera_cone():
    axis = np.array([1.0, 0, 0])
    center_error, radius, budget = np.deg2rad([0.397, 4.618, 5 - 0.00155])
    normal = np.array([np.cos(center_error), np.sin(center_error), 0.0])
    target, hi = np.zeros(7), np.ones(7)

    def rotate(radius, budget, step):
        return aligned_joint_target(
            target,
            np.eye(6, 7),
            axis,
            axis,
            normal,
            radius,
            step,
            -hi,
            hi,
            orientation_budget=budget,
        )[5]

    required = center_error + radius - budget
    np.testing.assert_allclose(rotate(radius, budget, 0.01), required)
    np.testing.assert_allclose(rotate(radius, budget, required / 2), required / 2)
    assert rotate(radius, None, 0.01) == 0
    assert rotate(radius / 2, budget, 0.01) == 0
    assert rotate(budget + 0.001, budget, 0.01) == 0


def test_moving_panel_adds_only_receding_tilt_within_joint_travel():
    target = np.zeros(7)
    axis = np.array([1.0, 0, 0])
    for direction in (-1, 1):
        normal = np.array([np.cos(0.1), direction * np.sin(0.1), 0])
        for yaw, limit, expected in [(0.02, 1, 0.03), (-0.02, 1, 0.01), (0.02, 0.015, 0.015)]:
            hi = np.full(7, limit)
            adjusted = aligned_joint_target(
                target,
                np.eye(6, 7),
                axis,
                axis,
                normal,
                0,
                0.01,
                -hi,
                hi,
                panel_angular_step=np.array([0, 0, direction * yaw]),
            )
            np.testing.assert_allclose(adjusted[5], direction * expected)
            np.testing.assert_array_equal(adjusted[:5], target[:5])


@pytest.mark.parametrize("side", [-1, 1])
def test_weak_contact_only_restores_missing_pad_advance_in_the_normal_direction(side):
    from types import SimpleNamespace

    from alexdoor_xas.policies.panel_alignment import support_weak_contact

    setup = SimpleNamespace(
        hold_force_n=0.1, normal_admittance_m_n_s=0.0005, compression_m=0.003, sustain_s=0.5
    )
    dt = 1 / 60
    jac = np.eye(6, 7)
    normal = np.array([side, 0, 0])
    lever = np.array([0, side * 0.02, 0])
    velocity = np.array([side * 0.009, 0, 0, 0, 0, 0.12, 0])
    target = np.array([side * 0.0001, 0.0001, 0, 0, 0, 0.001, 0])

    def apply(force, limit=1.0):
        hi = np.ones(7)
        hi[0] = limit
        return support_weak_contact(
            target, np.zeros(7), velocity, jac, lever, normal, force, setup, dt, -hi, hi
        )

    for force in (None, np.nan, setup.hold_force_n, 0.3):
        np.testing.assert_array_equal(apply(force), target)
    # Measured pad advance is 110 um, requested advance 80 um.
    np.testing.assert_allclose(apply(0.04) - target, np.r_[30.5e-6 * normal, np.zeros(4)])
    np.testing.assert_allclose(apply(0.04, 0.00011)[0], side * 0.00011)
    velocity[0] = side * 0.003
    np.testing.assert_array_equal(apply(0.0), target)
    velocity[0] = side * 0.1
    np.testing.assert_allclose(apply(-0.01)[0], side * 0.0002)
    jac[0, 0] = 0
    np.testing.assert_array_equal(apply(0.0), target)
