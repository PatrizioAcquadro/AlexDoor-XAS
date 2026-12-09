from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alexdoor_xas.action.frames import ObjectFrame
from alexdoor_xas.policies.a1_teacher import SensorA1Teacher
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup


def teacher_fixture(setup=None, **options):
    monitor = SimpleNamespace(config=SimpleNamespace(force_window_s=0.1))
    return SensorA1Teacher(
        None,
        None,
        None,
        np.eye(4),
        monitor,
        ProbeSetup() if setup is None else setup,
        1 / 60,
        (-np.ones(7), np.ones(7)),
        None,
        np.ones(7),
        **options,
    )


@pytest.mark.parametrize("phase", ["push", "hold", "contact"])
def test_loaded_wrist_slew_preserves_translation_and_only_limits_loaded_rotation(phase):
    teacher = teacher_fixture(loaded_wrist_rate_rad_s=np.deg2rad(2))
    baseline = teacher_fixture()
    teacher.phase = baseline.phase = phase
    previous = ObjectFrame(np.zeros(3), np.eye(3))
    goal = np.array([0.001, 0.002, 0.003])
    normal = previous.rot[:, 0]
    for target_deg in (0, 0.02, 1.3):
        orientation = Rotation.from_euler("y", target_deg, degrees=True).as_matrix()
        expected, original = baseline.loaded_pose(previous, goal, orientation, normal)
        position, result = teacher.loaded_pose(previous, goal, orientation, normal)
        np.testing.assert_allclose(position, expected)
        step = Rotation.from_matrix(original).magnitude()
        if phase in ("push", "hold"):
            step = min(step, teacher.dt * np.deg2rad(2))
        np.testing.assert_allclose(Rotation.from_matrix(result).as_rotvec(), [0, step, 0])


def test_settling_servo_blends_current_torque_estimate_only_after_full_push():
    teacher = teacher_fixture(settling_force_n=0.05)
    teacher.contact.mean_normal_force = lambda now, duration: 0.025
    evidence = SimpleNamespace(time_s=1.0, interval_normal_estimate_n=0.10)
    push_error = teacher.setup.contact_load_guard_n - 0.025
    assert teacher.pressure_error(1.0, 1.0, None) == pytest.approx(push_error)
    assert teacher.pressure_error(1.0, 0.5, evidence) == pytest.approx((push_error - 0.05) / 2)
    assert teacher.pressure_error(1.0, 0.0, evidence) == pytest.approx(-0.05)
    with pytest.raises(ValueError, match="missing_current_pressure_estimate"):
        teacher.pressure_error(1.01, 0.0, evidence)
    evidence.interval_normal_estimate_n = None
    with pytest.raises(ValueError, match="missing_current_pressure_estimate"):
        teacher.pressure_error(1.0, 0.0, evidence)


def test_windowed_servo_uses_current_torque_estimates_and_discards_a_clock_gap():
    teacher = teacher_fixture(windowed_pressure_feedback=True, settling_force_n=0.05)
    dt = teacher.dt
    for k, value in enumerate([1, 0, 0, 0, 0, 0, 0]):
        t = k * dt
        observation = SimpleNamespace(time_s=t, interval_normal_estimate_n=value)
        result = teacher.pressure_error(t, 0, observation)
        assert result == pytest.approx(0.05 - (1 / (k + 1) if k < 6 else 0))
        assert teacher.pressure_error(t, 0, observation) == result
    observation = SimpleNamespace(time_s=1, interval_normal_estimate_n=0.01)
    assert teacher.pressure_error(1, 0, observation) == pytest.approx(0.04)
    with pytest.raises(ValueError, match="current_pressure"):
        teacher.pressure_error(1 + dt, 0, observation)


@pytest.mark.parametrize("force_error", [-0.5, 0, 0.5])
def test_settling_admittance_preserves_full_push_and_transports_the_loaded_hand(force_error):
    options = dict(
        hold_goal_deg=45,
        settling_force_n=0.1,
        transport_surface_motion=True,
        limit_pressure_rate=True,
    )
    teacher = teacher_fixture(**options, use_settling_admittance=True)
    prior = teacher_fixture(**options)
    speed, compliance = 0.007, 0.001
    for fraction in (0.0, 0.5, 1.0):
        args = dict(pushing=fraction > 0, motion_fraction=fraction)
        old = prior.loaded_advance(0, force_error, speed, compliance, **args)
        new = teacher.loaded_advance(0, force_error, speed, compliance, **args)
        held = teacher.dt * (speed + teacher.setup.normal_admittance_m_n_s * force_error)
        assert new == pytest.approx(fraction * old + (1 - fraction) * held)


def test_settling_admittance_requires_a_reachable_control_mode():
    for options in (dict(hold_goal_deg=45), dict(settling_force_n=0.1)):
        with pytest.raises(ValueError, match="force demand and observed opening goal"):
            teacher_fixture(**options, use_settling_admittance=True)


def test_bounded_teacher_uses_redundant_joint_at_calibration_edge():
    teacher = teacher_fixture()
    jacobian = np.c_[np.eye(6), np.eye(6)[:, 0]]
    q = np.zeros(7)
    q[0] = 1
    step = teacher.joint_step(jacobian, q, np.eye(6)[0])
    assert abs(step[0]) < 1e-8 and step[-1] > 0
    assert np.max(abs(step)) <= teacher.setup.max_joint_speed * teacher.dt
    assert np.all(q + step <= teacher.upper)


def test_precontact_reanchor_requires_room_for_both_projected_fingertips():
    teacher = teacher_fixture(reanchor_precontact=True)
    teacher.contact.faces = (np.array([[0.0, 0.1, 0.0]]),) * 2
    patch = SimpleNamespace(
        world_pose=ObjectFrame(np.zeros(3), np.eye(3)),
        finger_clearance_m=(0.04, 0.02),
    )
    tool = ObjectFrame(np.array([-0.031, 0.013, 0.0]), np.eye(3))
    tangent = teacher.fit_precontact_footprint(patch, tool, -0.001, 0.0)
    np.testing.assert_allclose(tangent, [0.0, 0.013, 0.0])
    assert teacher.fit_precontact_footprint(patch, tool, -0.02, 0.0) is None
    patch.finger_clearance_m = (0.04, 0.013)
    assert teacher.fit_precontact_footprint(patch, tool, -0.001, 0.0) is None
    patch.finger_clearance_m = (0.04, None)
    assert teacher.fit_precontact_footprint(patch, tool, -0.001, 0.0) is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_normal_correction_redistributes_at_a_joint_bound_and_preserves_infeasible_step(sign):
    step = np.zeros(3)
    hi = np.array([0.001, 0.005, 0.002])
    axis = np.array([1.0, 1.0, 0.0])
    apply = SensorA1Teacher.correct_normal_step
    np.testing.assert_allclose(
        apply(step, -hi, hi, axis, sign * 0.005), sign * np.array([0.001, 0.004, 0.0])
    )
    np.testing.assert_array_equal(apply(step, -hi, hi, axis, sign * 0.008), step)
    np.testing.assert_array_equal(apply(step, -hi, hi, axis, 0.0), step)


def test_encoder_drift_backdrives_to_planning_range_under_rate_limit():
    teacher = teacher_fixture()
    limit = teacher.setup.max_joint_speed * teacher.dt
    q = np.zeros(7)
    q[:2] = [1 + limit / 2, -1 - 2 * limit]
    step = teacher.joint_step(np.eye(6, 7), q, np.array([1, -1, 0, 0, 0, 0]))
    np.testing.assert_allclose(step[:2], [-limit / 2, limit])
    assert np.max(np.abs(step)) <= limit


@pytest.mark.parametrize("phase", ["push", "hold"])
def test_loaded_teacher_can_hold_the_previous_target_through_elastic_deflection(phase):
    previous = np.zeros(7)
    previous[1] = 1.0
    teacher = teacher_fixture(delivered_arm_target=lambda: previous)
    teacher.phase = phase
    limit = teacher.setup.max_joint_speed * teacher.dt
    q = previous.copy()
    q[0] += 2 * limit
    q[1] += 2 * limit
    lo, hi = teacher.step_bounds(q)
    assert q[1] + hi[1] == pytest.approx(previous[1])
    assert q[1] + lo[1] == pytest.approx(previous[1] - limit)
    # The other joint also lags, but remains in range and keeps its usual IK bounds.
    assert (lo[0], hi[0]) == (-limit, limit)
    # The nominal unloaded case has the same bounds in both coordinates.
    np.testing.assert_allclose(
        teacher.step_bounds(previous), teacher_fixture().step_bounds(previous)
    )
    teacher.phase = "approach"
    np.testing.assert_allclose(teacher.step_bounds(q), teacher_fixture().step_bounds(q))


def test_loaded_handoff_preserves_preload_and_force_feedback_can_unload():
    setup = ProbeSetup()
    teacher = teacher_fixture()
    elastic = 0.0006
    assert teacher.loaded_advance(elastic, -0.8, 0, 0.0005, pushing=True) > elastic
    assert teacher.loaded_advance(elastic, -0.8, 0, 0.0005, pushing=False) < elastic
    assert teacher.loaded_advance(elastic, 0, 0, 0.0005, pushing=False) == elastic
    assert (
        teacher.loaded_advance(setup.compression_m, 1, 0, 0.0005, pushing=True)
        == setup.compression_m
    )
    for pushing in (True, False):
        assert np.isclose(
            teacher.loaded_advance(elastic, 0, 0.009, 0.0005, pushing=pushing),
            elastic + teacher.dt * 0.009,
        )


def test_teacher_holds_until_observed_opening_settles():
    teacher = teacher_fixture()
    for tick in range(200):
        assert not teacher.stable_hold(tick / 60, np.deg2rad(45 + tick / 60))
    for tick in range(200, 381):
        held = teacher.stable_hold(tick / 60, np.deg2rad(45 + 200 / 60))
    assert held


def test_retained_opening_allows_slow_outward_motion_but_restarts_after_missing_support():
    teacher = teacher_fixture(hold_goal_deg=45, retained_opening_hold=True)
    for i in range(179):
        assert not teacher.stable_hold(i / 60, np.deg2rad(45 + 0.8 * i / 60))
    assert teacher.stable_hold(179 / 60, np.deg2rad(45 + 0.8 * 179 / 60))
    assert not teacher.stable_hold(4, np.deg2rad(48))
    for i in range(1, 181):
        assert not teacher.stable_hold(4 + i / 60, np.deg2rad(38))


@pytest.mark.parametrize(
    "initial,final,ready", [(42.1, 45, True), (40, 45, False), (42.1, 44.4, False)]
)
def test_supported_ramp_counts_only_with_a_settled_goal_at_withdrawal(initial, final, ready):
    teacher = teacher_fixture(
        setup=ProbeSetup(angular_speed=np.deg2rad(1)),
        hold_goal_deg=45,
        retained_opening_hold=True,
        hold_ramp_s=3,
        count_hold_ramp=True,
    )
    for tick in range(180):
        angle = initial + (final - initial) * min(tick / 149, 1)
        decision = teacher.stable_hold(tick / 60, np.deg2rad(angle))
        if tick < 179:
            assert not decision
    assert decision is ready
    assert not teacher.stable_hold(4, np.deg2rad(final))


@pytest.mark.parametrize("force_error", [-2.0, 2.0])
def test_pressure_spikes_bound_relative_trim_while_transport_tracks_moving_surface(force_error):
    teacher = teacher_fixture(limit_pressure_rate=True, transport_surface_motion=True)
    limit = teacher.setup.compression_m * teacher.dt / teacher.setup.sustain_s
    for fraction in (0.0, 0.5, 1.0):
        step = teacher.loaded_advance(
            0.0, force_error, 0.009, 0.1, pushing=True, motion_fraction=fraction
        )
        assert step == pytest.approx(0.009 * teacher.dt + np.sign(force_error) * limit)
    # A closing leaf still transports the hand in the opposite direction during hold.
    assert teacher.loaded_advance(
        0.0, 0.0, -0.003, 0.1, pushing=False, motion_fraction=0.0
    ) == pytest.approx(-0.003 * teacher.dt)


@pytest.mark.parametrize("speed", [-0.015, 0.0, 0.015])
def test_moving_surface_preserves_compression_limit_in_its_own_frame(speed):
    teacher = teacher_fixture(transport_surface_motion=True, limit_pressure_rate=True)
    cap = teacher.setup.compression_m
    for sign in (-1, 1):
        offset = teacher.loaded_advance(
            sign * cap, sign * 2, speed, 0.1, pushing=False, motion_fraction=0
        )
        assert offset - teacher.dt * speed == pytest.approx(sign * cap)


def test_surface_transport_tapers_only_forward_drive_and_preserves_small_pressure_corrections():
    teacher = teacher_fixture(limit_pressure_rate=True, transport_surface_motion=True)
    speed = 0.001
    floor = teacher.setup.precontact_m / teacher.setup.approach_s
    correction = -np.expm1(-teacher.dt / teacher.contact.config.force_window_s) * 0.0001 * 0.01
    for drive in (0.0, 0.5, 1.0):
        step = teacher.loaded_advance(0, 0.01, speed, 0.0001, pushing=True, motion_fraction=drive)
        assert step == pytest.approx(teacher.dt * (speed + drive * (floor - speed)) + correction)


@pytest.mark.parametrize("ramp_s", [0.0, 3.0])
def test_observed_goal_removes_push_drive_and_reacquires_after_closure(ramp_s):
    teacher = teacher_fixture(hold_goal_deg=45.0, hold_ramp_s=ramp_s)
    teacher.transition("push", 0.0)
    teacher.best_angle, teacher.progress_time = 0.0, 0.0
    band = teacher.setup.angular_speed * ramp_s
    assert teacher.opening_drive(0.0, teacher.hold_goal - band - 0.01) == 1.0
    if ramp_s:
        assert teacher.opening_drive(0.1, teacher.hold_goal - band / 2) == pytest.approx(0.5)
    assert teacher.opening_drive(0.2, teacher.hold_goal) == 0.0
    assert teacher.phase == "hold"
    assert teacher.loaded_advance(0.001, 0, 0.01, 0.0005, pushing=False, motion_fraction=0) == 0.001
    assert (
        teacher.loaded_advance(0.001, 0.1, 0.01, 0.0005, pushing=False, motion_fraction=0) > 0.001
    )
    for tick in range(round(teacher.setup.hold_settle_s / teacher.dt)):
        assert not teacher.stable_hold(0.2 + tick * teacher.dt, teacher.hold_goal)
    assert teacher.stable_hold(0.2 + teacher.setup.hold_settle_s, teacher.hold_goal)
    assert teacher.opening_drive(4.0, np.deg2rad(43.0)) > 0
    assert teacher.phase == "push" and not teacher.hold_angles
    with pytest.raises(ValueError, match="stalled_before_observed"):
        teacher.opening_drive(4.0 + teacher.setup.stall_s, np.deg2rad(43.0))


def test_observed_pace_tracks_panel_rotation_and_keeps_the_actual_hold_goal():
    teacher = teacher_fixture(hold_goal_deg=45, push_pace_deg_s=0.5)
    teacher.transition("push", 10.0)
    teacher.best_angle, teacher.progress_time = 0.0, 10.0
    assert teacher.opening_drive(10, 0) == 1
    assert teacher.opening_drive(11, np.deg2rad(0.75)) == pytest.approx(0.5)
    assert teacher.opening_drive(12, np.deg2rad(3)) == 0
    assert teacher.opening_drive(15, np.deg2rad(3)) == 0
    assert teacher.phase == "push"
    assert teacher.opening_drive(16, np.deg2rad(3)) == 1
    assert teacher.opening_drive(100, np.deg2rad(45)) == 0
    assert teacher.phase == "hold"
    assert teacher.opening_drive(101, np.deg2rad(43)) == 1
    assert teacher.push_origin_angle == pytest.approx(np.deg2rad(43))
    with pytest.raises(ValueError, match="positive rate"):
        teacher_fixture(hold_goal_deg=45, push_pace_deg_s=0)


def test_paced_coasting_preserves_push_preload_and_scales_the_starting_speed():
    teacher = teacher_fixture(
        hold_goal_deg=45, hold_ramp_s=3, push_pace_deg_s=0.5, settling_force_n=0.03
    )
    teacher.contact.mean_normal_force = lambda now, duration: 0.025
    teacher.transition("push", 0)
    teacher.best_angle, teacher.progress_time = 0, 0
    teacher.opening_drive(0, 0)
    angle = np.deg2rad(2)
    drive = teacher.opening_drive(1, angle)
    assert drive == 0 and teacher.goal_drive(angle) == 1
    demand = teacher.setup.push_force_n or teacher.setup.contact_load_guard_n
    evidence = SimpleNamespace(time_s=1.0, interval_normal_estimate_n=0.04)
    error = teacher.pressure_error(1.0, teacher.goal_drive(angle), evidence)
    assert error == pytest.approx(demand - 0.04)
    step = teacher.loaded_advance(0, error, 0.003, 0.1, pushing=True, motion_fraction=drive)
    assert step == pytest.approx(
        teacher.dt * (0.003 + teacher.setup.normal_admittance_m_n_s * error)
    )
    nominal = teacher.setup.precontact_m / teacher.setup.approach_s
    assert teacher.loaded_advance(0, 0, 0, 0.1, pushing=True) == pytest.approx(
        teacher.dt * nominal * teacher.push_pace / teacher.setup.angular_speed
    )
    near_goal = teacher.hold_goal - 0.5 * teacher.setup.angular_speed * teacher.hold_ramp_s
    assert teacher.goal_drive(near_goal) == pytest.approx(0.5)
    teacher.transition("hold", 2)
    assert teacher.pressure_error(
        1.0, teacher.goal_drive(teacher.hold_goal), evidence
    ) == pytest.approx(-0.01)


def test_stall_within_observed_resolution_can_hold_and_legacy_stall_still_works():
    for options, angle in (({"hold_goal_deg": 45.0}, 44.8), ({}, 30.0)):
        teacher = teacher_fixture(**options)
        teacher.transition("push", 0.0)
        teacher.best_angle, teacher.progress_time = np.deg2rad(angle), 0.0
        assert teacher.opening_drive(teacher.setup.stall_s, np.deg2rad(angle)) == 0
        assert teacher.phase == "hold"


def test_loaded_rgbd_updates_retain_pressure_and_spread_tangential_corrections():
    teacher = teacher_fixture()
    previous = ObjectFrame(np.array([0.01, 0.2, 0.3]), np.eye(3))
    goal = previous.origin + np.array([0.0002, 0.001, 0])
    orientation = Rotation.from_euler("z", 0.003).as_matrix()
    position, rot = teacher.loaded_pose(previous, goal, orientation, np.array([1, 0, 0]))
    assert np.isclose(position[0], goal[0])
    assert previous.origin[1] < position[1] < goal[1]
    assert 0 < Rotation.from_matrix(rot).magnitude() < 0.003
    for _ in range(90):
        position, rot = teacher.loaded_pose(
            ObjectFrame(position, rot), goal, orientation, np.array([1, 0, 0])
        )
    np.testing.assert_allclose(position, goal, atol=1e-9)
    np.testing.assert_allclose(rot, orientation, atol=1e-8)


@pytest.mark.parametrize("preload", [0.0, 0.0015, 0.003])
@pytest.mark.parametrize("trapezoidal", [False, True])
@pytest.mark.parametrize("distance", [None, 0.04])
def test_anchored_release_unloads_once_and_finishes_straight_with_the_same_wrist(
    preload, trapezoidal, distance
):
    teacher = teacher_fixture(
        anchored_release=True,
        delivered_arm_target=lambda: np.zeros(7),
        trapezoidal_withdrawal=trapezoidal,
        withdrawal_distance_m=distance,
    )
    rotation = Rotation.from_euler("zyx", [0.8, -0.02, 0.1]).as_matrix()
    origin = np.array([0.2, 0.23, 1.09])
    axis = np.array([np.cos(0.79), np.sin(0.79), 0])
    teacher.release_anchor = ObjectFrame(origin.copy(), rotation.copy())
    teacher.release_normal = axis
    teacher.release_preload = preload
    retreats = []
    for t in (0, teacher.dt, 0.1, teacher.setup.release_s, teacher.setup.release_s + 1):
        position, wrist = teacher.anchored_withdrawal(t)
        back = (origin - position) @ axis
        np.testing.assert_allclose(position, origin - back * axis)
        np.testing.assert_array_equal(wrist, rotation)
        retreats.append(back)
    assert retreats[0] == 0 < retreats[1] < retreats[2]
    assert retreats[2] >= preload
    travel = teacher.setup.precontact_m if distance is None else distance
    assert retreats[3] == pytest.approx(travel + preload)
    assert retreats[4] == retreats[3]
    if trapezoidal:
        window = teacher.contact.config.force_window_s
        cruise = travel / (teacher.setup.release_s - window)
        for t in (window, teacher.setup.release_s / 2):
            before, _ = teacher.anchored_withdrawal(t)
            after, _ = teacher.anchored_withdrawal(t + teacher.dt)
            assert (before - after) @ axis == pytest.approx(cruise * teacher.dt)
    teacher.reset()
    assert teacher.release_anchor is None and teacher.release_normal is None


@pytest.mark.parametrize("anchored,distance", [(False, 0.04), (True, 0), (True, np.nan)])
def test_invalid_withdrawal_distance(anchored, distance):
    with pytest.raises(ValueError, match="Withdrawal distance"):
        teacher_fixture(
            anchored_release=anchored,
            delivered_arm_target=lambda: np.zeros(7),
            withdrawal_distance_m=distance,
        )


def test_loaded_tangent_tracks_only_resolved_motion_without_altering_pressure():
    teacher = teacher_fixture()
    prior = ObjectFrame(np.zeros(3), np.eye(3))
    n = np.array([1.0, 0.0, 0.0])
    alpha = -np.expm1(-teacher.dt / teacher.contact.config.force_window_s)
    for y, z, expected in ((0.0003, 0.0004, 0.0), (0.003, 0.004, 0.004)):
        goal = np.array([0.0007, y, z])
        position, rotation = teacher.loaded_pose(prior, goal, np.eye(3), n, 0.001)
        np.testing.assert_allclose(
            position, [goal[0], alpha * 0.6 * expected, alpha * 0.8 * expected]
        )
        np.testing.assert_array_equal(rotation, prior.rot)


@pytest.mark.parametrize("swing", [-0.8, 0.0, 0.8])
def test_loaded_wrist_tracks_the_measured_normal_independently_of_in_plane_rotation(swing):
    teacher = teacher_fixture()
    teacher.follow_normal = True
    initial = Rotation.from_euler("zy", [0.1, 0.2]).as_matrix()
    offset = Rotation.from_euler("yx", [0.025, -0.05]).as_matrix()
    teacher.loaded_frame, teacher.contact_rotation = initial, offset
    # The swing axis is perpendicular to the original panel normal.
    actual = Rotation.from_rotvec(swing * initial[:, 2]).as_matrix() @ initial
    noisy_basis = actual @ Rotation.from_euler("x", 0.08).as_matrix()
    np.testing.assert_allclose(teacher.wrist_orientation(noisy_basis), actual @ offset, atol=1e-12)
    with pytest.raises(ValueError, match="normal_reversal"):
        teacher.wrist_orientation(initial @ Rotation.from_euler("z", np.pi).as_matrix())
    teacher.reset()
    np.testing.assert_allclose(teacher.wrist_orientation(noisy_basis), noisy_basis)


@pytest.mark.parametrize("tilt", [-0.06, 0.0, 0.06])
def test_contact_alignment_removes_tilt_preserving_roll_and_slews_the_first_command(tilt):
    panel = ObjectFrame(np.array([0.1, -0.2, 0.3]), Rotation.from_euler("z", 0.6).as_matrix())
    roll = Rotation.from_euler("x", 0.3).as_matrix()
    delivered = ObjectFrame(
        panel.origin, panel.rot @ Rotation.from_euler("y", tilt).as_matrix() @ roll
    )
    for align in (False, True):
        teacher = teacher_fixture(align_contact_normal=align)
        teacher.delivered_target_pose = lambda: delivered
        teacher.begin_push(panel, 0, 1)
        goal = teacher.wrist_orientation(panel.rot)
        np.testing.assert_allclose(goal, panel.rot @ roll if align else delivered.rot, atol=1e-12)
        _, command = teacher.loaded_pose(delivered, delivered.origin, goal, panel.rot[:, 0])
        step = Rotation.from_matrix(command @ delivered.rot.T).magnitude()
        alpha = -np.expm1(-teacher.dt / teacher.contact.config.force_window_s)
        assert step == pytest.approx(alpha * abs(tilt) if align else 0)


def test_loaded_joint_ik_preserves_redundant_preload_at_takeover():
    import torch

    # Two joints share one Cartesian direction, so their relative spring
    # deflection is invisible in the pose alone.
    previous = np.array([0.012, 0, 0, 0, 0, 0, -0.012])
    jac = torch.eye(6, 7, dtype=torch.float64)
    jac[0, 6] = 1

    def forward(q):
        pose = torch.eye(4, dtype=q.dtype).unsqueeze(0)
        pose[0, :3, 3] = jac[:3] @ q[0]
        return pose, jac[None]

    t = teacher_fixture(
        delivered_arm_target=lambda: previous, loaded_position_bounds=(-np.ones(7), np.ones(7))
    )
    t.chain = SimpleNamespace(forward=forward, array=torch.as_tensor)
    measured = np.zeros(7)
    for advance in [0.0, 0.0002]:
        step = t.loaded_joint_action(
            measured, measured, np.array([advance, 0, 0]), np.eye(3), np.array([1.0, 0, 0]), 1.0
        )
        np.testing.assert_allclose(step[[0, 6]], previous[[0, 6]] + advance / 2, atol=1e-10)
