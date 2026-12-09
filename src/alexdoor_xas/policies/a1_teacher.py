"""Sensor-only push-door demonstrator. Its output is a measured-state joint delta."""

from collections import deque

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from alexdoor_xas.action.frames import ObjectFrame
from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.observations import observation_columns
from alexdoor_xas.qualification.synthetic_probe import (
    contact_ramp_offset,
    hold_entry_angle,
    retained_opening_ready,
)


class SensorA1Teacher:
    action_space = A1_JOINT_DELTA
    chunk_size = 1

    def __init__(
        self,
        binding,
        robot_asset,
        chain,
        root_world,
        contact,
        setup,
        dt,
        planning_bounds,
        delivered_target_pose,
        joint_stiffness,
        *,
        resolve_tangent=False,
        resolve_acquisition_tangent=False,
        follow_normal=False,
        align_contact_normal=False,
        loaded_wrist_rate_rad_s=None,
        hold_goal_deg=None,
        retained_opening_hold=False,
        count_hold_ramp=False,
        hold_ramp_s=0.0,
        push_pace_deg_s=None,
        limit_pressure_rate=False,
        windowed_pressure_feedback=False,
        transport_surface_motion=False,
        settling_force_n=None,
        use_settling_admittance=False,
        match_settling_normal=False,
        match_push_normal=False,
        anchored_release=False,
        external_withdrawal=False,
        loaded_position_bounds=None,
        delivered_arm_target=None,
        trapezoidal_withdrawal=False,
        withdrawal_distance_m=None,
        reanchor_precontact=False,
    ):
        self.binding, self.robot_asset = binding, robot_asset
        self.lower, self.upper = map(np.asarray, planning_bounds)
        if not (self.lower.shape == self.upper.shape == (7,) and (self.lower < self.upper).all()):
            raise ValueError("Invalid seven-joint planning domain")
        self.chain = chain
        self.root = np.asarray(root_world)
        self.contact, self.setup, self.dt = contact, setup, dt
        self.resolve_tangent = resolve_tangent
        self.resolve_acquisition_tangent = resolve_acquisition_tangent
        self.reanchor_precontact = reanchor_precontact
        self.follow_normal = follow_normal
        self.align_contact_normal = align_contact_normal
        if loaded_wrist_rate_rad_s is not None and (
            not np.isfinite(loaded_wrist_rate_rad_s) or loaded_wrist_rate_rad_s <= 0
        ):
            raise ValueError("Loaded wrist rate must be finite and positive")
        self.loaded_wrist_rate_rad_s = loaded_wrist_rate_rad_s
        if hold_goal_deg is not None and not 0 < hold_goal_deg < 180:
            raise ValueError("Expected an observed opening goal between zero and 180 degrees")
        if (
            not np.isfinite(hold_ramp_s)
            or hold_ramp_s < 0
            or (hold_goal_deg is None and hold_ramp_s)
        ):
            raise ValueError("Invalid observed opening ramp duration")
        self.hold_goal = None if hold_goal_deg is None else np.deg2rad(hold_goal_deg)
        if retained_opening_hold and self.hold_goal is None:
            raise ValueError("A retained opening requires an observed task goal")
        self.retained_opening_hold = retained_opening_hold
        if count_hold_ramp and not (retained_opening_hold and hold_ramp_s > 0):
            raise ValueError("Counting the hold ramp requires retained opening and a positive ramp")
        self.hold_entry = (
            hold_entry_angle(self.hold_goal, setup, hold_ramp_s) if count_hold_ramp else None
        )
        self.hold_ramp_s = hold_ramp_s
        if push_pace_deg_s is not None and (
            self.hold_goal is None or not np.isfinite(push_pace_deg_s) or push_pace_deg_s <= 0
        ):
            raise ValueError("Observed push pacing requires a positive rate and an opening goal")
        self.push_pace = None if push_pace_deg_s is None else np.deg2rad(push_pace_deg_s)
        self.push_speed_floor = setup.precontact_m / setup.approach_s
        if self.push_pace is not None:
            self.push_speed_floor *= min(1.0, self.push_pace / setup.angular_speed)
        self.limit_pressure_rate = limit_pressure_rate
        self.windowed_pressure_feedback = windowed_pressure_feedback
        self.transport_surface_motion = transport_surface_motion
        if settling_force_n is not None and not (
            setup.loaded_force_n < settling_force_n <= setup.contact_load_guard_n
        ):
            raise ValueError(
                "Settling pressure demand must lie in the configured loaded force range"
            )
        self.settling_force_n = settling_force_n
        if use_settling_admittance and (settling_force_n is None or self.hold_goal is None):
            raise ValueError(
                "Settling admittance requires a force demand and observed opening goal"
            )
        self.use_settling_admittance = use_settling_admittance
        if match_settling_normal and self.hold_goal is None:
            raise ValueError("Matching settling travel requires an observed opening goal")
        self.match_settling_normal = match_settling_normal
        self.match_push_normal = match_push_normal
        if anchored_release and not callable(delivered_arm_target):
            raise ValueError("Anchored release requires acknowledged arm targets")
        self.anchored_release = anchored_release
        self.external_withdrawal = external_withdrawal
        self.loaded_position_bounds = loaded_position_bounds
        if loaded_position_bounds is not None:
            lo, hi = map(np.asarray, loaded_position_bounds)
            if not (
                callable(delivered_arm_target)
                and lo.shape == hi.shape == (7,)
                and np.all(np.isfinite(lo) & np.isfinite(hi) & (lo < hi))
            ):
                raise ValueError(
                    "Loaded setpoint IK requires supported bounds and acknowledged targets"
                )
        if trapezoidal_withdrawal and not anchored_release:
            raise ValueError("Trapezoidal withdrawal requires an anchored release")
        self.trapezoidal_withdrawal = trapezoidal_withdrawal
        if withdrawal_distance_m is not None and (
            not anchored_release
            or not np.isfinite(withdrawal_distance_m)
            or withdrawal_distance_m <= 0
        ):
            raise ValueError("Withdrawal distance requires a positive length and anchored release")
        self.withdrawal_distance = (
            setup.precontact_m if withdrawal_distance_m is None else withdrawal_distance_m
        )
        self.delivered_arm_target = delivered_arm_target
        self.delivered_target_pose = delivered_target_pose
        self.joint_stiffness = np.asarray(joint_stiffness, dtype=float)
        if self.joint_stiffness.shape != (7,) or not (
            np.isfinite(self.joint_stiffness).all() and (self.joint_stiffness > 0).all()
        ):
            raise ValueError("Expected seven positive motion stiffnesses")
        self.reset()

    def reset(self, seed=0):
        self.phase = "approach"
        self.phase_start = self.initial_normal = self.identity = None
        self.best_angle = self.progress_time = self.park = None
        self.push_origin_angle = None
        self.pressure = 0.0
        self.pressure_readings = deque()
        self.contact_tangent = np.zeros(3)
        self.contact_rotation = np.eye(3)
        self.loaded_frame = None
        self.start_tool = None
        self.release_anchor = self.release_normal = self.release_preload = None
        self.approach_error = np.inf
        self.approach_progress_time = None
        self.precontact_reanchor_m = None
        self.hold_angles = deque()

    def chunk_source(self, observe, **options):
        return self.propose

    def action(self, observation, _io, _binding):
        """Use the sensor-guided controller until the runner hands off at contact."""
        return self.propose(observation)[0]

    def transition(self, phase, now):
        self.phase, self.phase_start = phase, now
        if phase == "push":
            self.push_origin_angle = None

    def observe_panel(self, observation):
        now = observation.time_s
        local = observation.estimate.local
        patch = validate_local_contact(local, now, generation=observation.generation)
        identity = (local.generation, patch.patch_id)
        if self.identity is not None and self.identity != identity:
            raise ValueError("teacher_lost_selected_material")
        self.identity = identity
        panel = patch.world_pose
        normal = panel.rot[:, 0]
        if self.initial_normal is None:
            self.initial_normal = normal.copy()
            self.phase_start = now
        angle = np.arctan2(
            np.linalg.norm(np.cross(self.initial_normal, normal)), self.initial_normal @ normal
        )
        return patch, angle

    def has_contact(self, now):
        evidence = self.contact.result
        return (
            evidence is not None
            and evidence.status == "contact"
            and abs(evidence.time_s - now) < 1e-8
        )

    def begin_push(self, panel, angle, now):
        delivered = self.delivered_target_pose()
        self.contact_tangent = panel.point_from_world(delivered.origin)
        self.contact_tangent[0] = 0.0
        self.contact_rotation = panel.rot.T @ delivered.rot
        if self.align_contact_normal:
            # Correct the inherited tilt in panel coordinates without twisting
            # the wrist. loaded_pose slews toward this goal from the last target.
            swing = self.normal_rotation(self.contact_rotation[:, 0], np.array([1.0, 0.0, 0.0]))
            self.contact_rotation = swing @ self.contact_rotation
        self.loaded_frame = panel.rot.copy()
        self.best_angle, self.progress_time = angle, now
        self.transition("push", now)

    def fit_precontact_footprint(self, patch, tool, normal_error, rotation_error):
        if (
            not self.reanchor_precontact
            or abs(normal_error) > self.setup.position_tolerance
            or rotation_error > self.setup.orientation_tolerance
            or any(m is None or not np.isfinite(m) for m in patch.finger_clearance_m)
        ):
            return None
        panel = patch.world_pose
        tangent = panel.rot.T @ (tool.origin - panel.origin)
        tangent[0] = 0.0
        radius = max(np.linalg.norm(face, axis=1).max() for face in self.contact.faces)
        shift = np.linalg.norm(tangent) + 2 * radius * np.sin(rotation_error / 2)
        if shift >= min(patch.finger_clearance_m):
            return None
        # This picks a different point in the observed patch. The live action
        # guard still checks the actual covers, uncertainty and swept path.
        return tangent

    def propose(self, observation):
        now = observation.time_s
        patch, angle = self.observe_panel(observation)
        panel = patch.world_pose
        normal = panel.rot[:, 0]
        columns = observation_columns(observation.features, self.binding)
        q = columns["joint_position"][:7]
        transform, jacobian = self.chain.forward(self.chain.array(q)[None])
        world = self.root @ transform[0].detach().cpu().numpy()
        tool = ObjectFrame(world[:3, 3], world[:3, :3])
        if self.start_tool is None:
            self.start_tool = tool
        evidence = self.contact.result
        loaded = self.has_contact(now)
        offset = -self.setup.precontact_m
        normal_weight = 0.0
        if self.phase == "approach":
            goal = panel.origin + normal * offset
            residual = tool.origin - goal
            rotation_error = Rotation.from_matrix(panel.rot @ tool.rot.T).magnitude()
            error = max(
                np.linalg.norm(residual) / self.setup.position_tolerance,
                rotation_error / self.setup.orientation_tolerance,
            )
            if error <= 1:
                self.transition("contact", now)
            elif now - self.phase_start >= self.setup.approach_s:
                if error <= self.approach_error - 1:
                    self.approach_error, self.approach_progress_time = error, now
                elif now - self.approach_progress_time >= self.setup.stall_s:
                    tangent = self.fit_precontact_footprint(
                        patch, tool, normal @ residual, rotation_error
                    )
                    if tangent is None:
                        raise ValueError("teacher_stalled_before_precontact")
                    self.contact_tangent = tangent
                    self.precontact_reanchor_m = float(np.linalg.norm(tangent))
                    self.transition("contact", now)
        if self.phase == "contact":
            offset = contact_ramp_offset(now - self.phase_start, self.setup)
            if loaded:
                self.begin_push(panel, angle, now)
            elif now - self.phase_start >= self.setup.contact_s + self.setup.stall_s:
                raise ValueError("teacher_no_observed_contact_after_acquisition")
        if self.phase in ("push", "hold"):
            if not loaded:
                raise ValueError("teacher_lost_observed_load")
            drive = self.opening_drive(now, angle)
            pressure_drive = self.goal_drive(angle)
            normal_weight = (
                pressure_drive * self.match_push_normal
                + (1 - pressure_drive) * self.match_settling_normal
            )
            delivered = self.delivered_target_pose()
            elastic = float((delivered.origin - tool.origin) @ normal)
            linear = self.root[:3, :3] @ jacobian[0, :3].detach().cpu().numpy()
            normal_jacobian = normal @ linear
            normal_speed = float(normal_jacobian @ columns["joint_velocity"][:7])
            compliance = float(np.sum(np.square(normal_jacobian) / self.joint_stiffness))
            # Control pressure from the latest complete servo interval. The
            # longer window still independently confirms or rejects contact.
            self.pressure = float((tool.origin - panel.origin) @ normal) + self.loaded_advance(
                elastic,
                self.pressure_error(now, pressure_drive, evidence),
                normal_speed,
                compliance,
                pushing=self.phase == "push",
                motion_fraction=1.0 if self.hold_goal is None else drive,
            )
            offset = self.pressure
            settling = self.phase == "hold" or (self.hold_entry is not None and pressure_drive < 1)
            if (
                not self.external_withdrawal
                and settling
                and self.stable_hold(now, angle)
                and self.phase == "hold"
            ):
                if self.anchored_release:
                    self.release_anchor = ObjectFrame(delivered.origin.copy(), delivered.rot.copy())
                    self.release_normal = normal.copy()
                    self.release_preload = float(np.clip(elastic, 0.0, self.setup.compression_m))
                self.transition("release", now)
        if self.phase == "release":
            u = min(1.0, (now - self.phase_start) / self.setup.release_s)
            if not self.anchored_release:
                offset = self.pressure * (1 - u) - self.setup.precontact_m * u
            if (
                u == 1
                and evidence is not None
                and evidence.status == "separated"
                and len(evidence.finger_separation_intervals_m) == 2
                and min(lo for lo, _ in evidence.finger_separation_intervals_m) >= 0.01
            ):
                self.park = self.delivered_arm_target() if self.anchored_release else q.copy()
                self.transition("stabilize", now)
        if self.phase == "stabilize":
            return (self.park - q)[None]
        # Damped differential IK uses only the calibrated URDF and measured q.
        if self.phase == "release" and self.anchored_release:
            goal, orientation = self.anchored_withdrawal(now - self.phase_start + self.dt)
        else:
            goal = panel.origin + panel.rot @ self.contact_tangent + normal * offset
            orientation = self.wrist_orientation(panel.rot)
        if self.phase in ("push", "hold"):
            bound = patch.pose_support.position_bound_m if self.resolve_tangent else 0.0
            goal, orientation = self.loaded_pose(delivered, goal, orientation, normal, bound)
        elif self.phase == "contact" and self.resolve_acquisition_tangent:
            goal, orientation = self.loaded_pose(
                self.delivered_target_pose(),
                goal,
                orientation,
                normal,
                patch.pose_support.position_bound_m,
            )
        if self.phase == "approach":
            u = min(1.0, (now - self.phase_start + self.dt) / self.setup.approach_s)
            blend = u * u * (3 - 2 * u)
            goal = self.start_tool.origin + blend * (goal - self.start_tool.origin)
            arc = Rotation.from_matrix(panel.rot @ self.start_tool.rot.T).as_rotvec()
            orientation = Rotation.from_rotvec(blend * arc).as_matrix() @ self.start_tool.rot
        if self.loaded_position_bounds is not None and self.phase in ("push", "hold"):
            return self.loaded_joint_action(
                q, columns["joint_velocity"][:7], goal, orientation, normal, normal_weight
            )[None]
        error = np.r_[
            goal - tool.origin, Rotation.from_matrix(orientation @ tool.rot.T).as_rotvec()
        ]
        j = jacobian[0].detach().cpu().numpy()
        j = np.concatenate((self.root[:3, :3] @ j[:3], self.root[:3, :3] @ j[3:]))
        step = self.joint_step(j, q, error)
        if normal_weight > 0 and self.phase in ("push", "hold"):
            target, target_jac = self.chain.forward(self.chain.array(q + step)[None])
            world_target = self.root @ target[0].detach().cpu().numpy()
            axis = normal @ self.root[:3, :3] @ target_jac[0, :3].detach().cpu().numpy()
            residual = normal_weight * (normal @ (goal - world_target[:3, 3]))
            low, high = self.step_bounds(q)
            step = self.correct_normal_step(step, low, high, axis, residual)
        return step[None]

    def loaded_joint_action(self, measured, velocity, goal, orientation, normal, normal_weight):
        # A loaded position servo already holds a joint-space deflection. Solve for
        # a change to those spring references without reassigning all seven preloads.
        previous = self.delivered_arm_target()
        transform, jac = self.chain.forward(self.chain.array(previous)[None])
        rotation = self.root[:3, :3]
        pose = self.root @ transform[0].detach().cpu().numpy()
        jac = jac[0].detach().cpu().numpy()
        jac = np.vstack((rotation @ jac[:3], rotation @ jac[3:]))
        error = np.r_[
            goal - pose[:3, 3], Rotation.from_matrix(orientation @ pose[:3, :3].T).as_rotvec()
        ]
        lower, upper = self.loaded_position_bounds
        speed = self.dt * self.setup.max_joint_speed
        travel = velocity * self.dt
        lo = np.clip(lower - np.minimum(travel, 0) - previous, -speed, speed)
        hi = np.clip(upper - np.maximum(travel, 0) - previous, -speed, speed)
        step = self.solve_joint_step(jac, error, lo, hi, np.zeros(7))
        if normal_weight > 0:
            target, target_jac = self.chain.forward(self.chain.array(previous + step)[None])
            actual = self.root @ target[0].detach().cpu().numpy()
            axis = normal @ rotation @ target_jac[0, :3].detach().cpu().numpy()
            step = self.correct_normal_step(
                step, lo, hi, axis, normal_weight * (normal @ (goal - actual[:3, 3]))
            )
        return (previous - measured) + step

    def anchored_withdrawal(self, elapsed):
        """Remove elastic preload and withdraw along the normal observed at handoff."""

        def blend(duration):
            u = np.clip(elapsed / duration, 0.0, 1.0)
            return u * u * (3 - 2 * u)

        window = self.contact.config.force_window_s
        duration = self.setup.release_s
        if self.trapezoidal_withdrawal:
            # Integrate a trapezoidal velocity profile, reaching cruise speed
            # as the stored preload finishes unloading.
            ramp = min(window, duration / 2)
            t = np.clip(elapsed, 0.0, duration)
            if t < ramp:
                area = t**2 / (2 * ramp)
            elif t > duration - ramp:
                area = duration - ramp - (duration - t) ** 2 / (2 * ramp)
            else:
                area = t - ramp / 2
            progress = area / (duration - ramp)
        else:
            progress = blend(duration)
        travel = self.release_preload * blend(window) + self.withdrawal_distance * progress
        return self.release_anchor.origin - travel * self.release_normal, self.release_anchor.rot

    def wrist_orientation(self, panel_rotation):
        if not self.follow_normal or self.loaded_frame is None:
            return panel_rotation @ self.contact_rotation
        # A plane normal determines two wrist degrees of freedom. Transport
        # the loaded wrist by their shortest rotation, preserving its roll.
        old, new = self.loaded_frame[:, 0], panel_rotation[:, 0]
        return self.normal_rotation(old, new) @ self.loaded_frame @ self.contact_rotation

    @staticmethod
    def normal_rotation(old, new):
        quaternion = np.r_[np.cross(old, new), 1.0 + old @ new]
        if np.linalg.norm(quaternion) <= 1e-8:
            raise ValueError("teacher_ambiguous_panel_normal_reversal")
        return Rotation.from_quat(quaternion).as_matrix()

    def loaded_pose(self, previous, goal, orientation, normal, position_bound_m=0.0):
        # A new RGB-D frame can shift the estimated contact point sideways.
        # Slew from the acknowledged target over the force observation window.
        # The normal component follows the acquisition ramp or pressure command.
        alpha = -np.expm1(-self.dt / self.contact.config.force_window_s)
        delta = goal - previous.origin
        along = normal * (normal @ delta)
        tangent = delta - along
        if position_bound_m is None or not np.isfinite(position_bound_m) or position_bound_m < 0:
            raise ValueError("teacher_missing_tangential_position_bound")
        distance = np.linalg.norm(tangent)
        # Only the part beyond the observed pose uncertainty resolves a
        # sideways displacement. Advance into the rotating leaf along its normal.
        if distance > position_bound_m:
            tangent *= (distance - position_bound_m) / distance
        else:
            tangent[:] = 0.0
        position = previous.origin + along + alpha * tangent
        arc = Rotation.from_matrix(orientation @ previous.rot.T).as_rotvec()
        step = alpha * arc
        if self.phase in ("push", "hold") and self.loaded_wrist_rate_rad_s is not None:
            limit = self.loaded_wrist_rate_rad_s * self.dt
            angle = np.linalg.norm(step)
            if angle > limit:
                step *= limit / angle
        return position, Rotation.from_rotvec(step).as_matrix() @ previous.rot

    def opening_drive(self, now, angle):
        """Use the observed rotation from the initial panel normal throughout push and hold."""
        tolerance = np.deg2rad(self.setup.tie_deg)
        if self.phase == "hold":
            if self.hold_goal is None or angle >= self.hold_goal - tolerance:
                return 0.0
            self.hold_angles.clear()
            self.best_angle, self.progress_time = angle, now
            self.transition("push", now)
        if angle > self.best_angle + tolerance:
            self.best_angle, self.progress_time = angle, now
        pace_drive = 1.0
        stall_s = self.setup.stall_s
        if self.push_pace is not None:
            if self.push_origin_angle is None:
                self.push_origin_angle = angle
            paced_angle = self.push_origin_angle + self.push_pace * (now - self.phase_start)
            pace_drive = float(np.clip(1 + (paced_angle - angle) / tolerance, 0, 1))
            # Coasting ahead of the requested opening is intentional.
            if pace_drive == 0:
                self.progress_time = now
            stall_s = max(stall_s, tolerance / self.push_pace + self.dt)
        stalled = now - self.progress_time >= stall_s
        if self.hold_goal is None:
            if not stalled:
                return 1.0
            if angle <= self.setup.orientation_tolerance:
                raise ValueError("teacher_no_observed_opening")
        else:
            remaining = self.hold_goal - angle
            if remaining > 0 and not stalled:
                return min(pace_drive, self.goal_drive(angle))
            if remaining > tolerance:
                raise ValueError("teacher_stalled_before_observed_opening_goal")
        self.transition("hold", now)
        return 0.0

    def goal_drive(self, angle):
        """Blend pushing into holding only as the observed panel reaches its task goal."""
        if self.phase == "hold":
            return 0.0
        band = self.setup.angular_speed * self.hold_ramp_s
        return float(np.clip((self.hold_goal - angle) / band, 0, 1)) if band else 1.0

    def pressure_error(self, now, drive, evidence):
        if self.windowed_pressure_feedback:
            push = self.setup.push_force_n or self.setup.contact_load_guard_n
            hold = (
                self.settling_force_n
                if self.settling_force_n is not None
                else self.setup.hold_force_n
            )
            return hold + drive * (push - hold) - self.observed_mean_pressure(now, evidence)
        lower = self.contact.mean_normal_force(now, self.dt)
        if lower is None:
            raise ValueError("teacher_missing_current_pressure")
        push_force = self.setup.push_force_n or self.setup.contact_load_guard_n
        if self.settling_force_n is None or (drive == 1.0 and self.push_pace is None):
            return self.setup.hold_force_n + drive * (push_force - self.setup.hold_force_n) - lower
        estimate = evidence.interval_normal_estimate_n
        if estimate is None or not np.isfinite(estimate) or abs(evidence.time_s - now) > 1e-9:
            raise ValueError("teacher_missing_current_pressure_estimate")
        if self.push_pace is not None:
            return self.settling_force_n + drive * (push_force - self.settling_force_n) - estimate
        # Blend from the supported push to regulation of the actual requested
        # light preload. Contact confirmation still uses its conservative bound.
        return drive * (push_force - lower) + (1 - drive) * (self.settling_force_n - estimate)

    def observed_mean_pressure(self, now, evidence):
        estimate = evidence.interval_normal_estimate_n
        if (
            estimate is None
            or not np.isfinite([now, evidence.time_s, estimate]).all()
            or abs(evidence.time_s - now) > 1e-9
        ):
            raise ValueError("teacher_missing_current_pressure_estimate")
        history = self.pressure_readings
        if history and now == history[-1][0]:
            if estimate != history[-1][1]:
                raise ValueError("different_pressure_at_same_time")
        else:
            if history and abs(now - history[-1][0] - self.dt) > 1e-9:
                history.clear()
            history.append((now, estimate))
        start = max(now - self.contact.config.force_window_s, history[0][0] - self.dt)
        while len(history) > 1 and history[0][0] <= start:
            history.popleft()
        return sum((t - max(t - self.dt, start)) * v for t, v in history) / (now - start)

    def stable_hold(self, now, angle):
        if self.retained_opening_hold and self.hold_angles:
            if abs(now - self.hold_angles[-1][0] - self.dt) > 1e-8:
                self.hold_angles.clear()
        self.hold_angles.append((now, angle))
        while now - self.hold_angles[0][0] > self.setup.hold_settle_s + 1e-8:
            self.hold_angles.popleft()
        if self.retained_opening_hold:
            return retained_opening_ready(
                [a for _, a in self.hold_angles],
                self.hold_goal - np.deg2rad(self.setup.tie_deg),
                self.setup,
                self.dt,
                entry_angle=self.hold_entry,
            )
        return now - self.hold_angles[0][0] >= self.setup.hold_settle_s - 1e-8 and np.ptp(
            [a for _, a in self.hold_angles]
        ) <= np.deg2rad(self.setup.tie_deg)

    def loaded_advance(
        self, elastic, force_error, normal_speed, compliance, *, pushing, motion_fraction=1.0
    ):
        # Preserve delivered spring deflection across acquisition. Advance the
        # rest target through the compliant servo; the force loop can slow or
        # reverse it as pressure builds.
        # Under confirmed support the encoder-measured hand speed tracks the
        # normal motion of the contacting surface, including inertial coasting.
        speed = max(normal_speed, self.push_speed_floor) if pushing else normal_speed
        # When following a moving surface, taper only the extra pushing pace.
        # The encoders still measure motion of the loaded hand during settling.
        transport = (
            normal_speed if self.transport_surface_motion or self.push_pace is not None else 0.0
        )
        speed = transport + motion_fraction * (speed - transport)
        # J K^-1 J^T converts observed force error to a rest-position change.
        # Apply that change over the measurement window, without integrating
        # the same filtered force error as a full correction on every tick.
        gain = -np.expm1(-self.dt / self.contact.config.force_window_s) * compliance
        if self.push_pace is not None:
            # Pacing changes forward drive. A coasting panel still needs loaded contact.
            gain = self.dt * self.setup.normal_admittance_m_n_s
        elif self.use_settling_admittance:
            # Per-tick displacement per newton. At the observed goal the
            # probe's admittance regulates preload relative to the moving hand.
            hold_gain = self.dt * self.setup.normal_admittance_m_n_s
            gain = motion_fraction * gain + (1 - motion_fraction) * hold_gain
        correction = gain * force_error
        if self.limit_pressure_rate:
            # Same bidirectional preload rate as the bounded force admittance
            # in the common probe. Only the relative pressure trim is limited.
            limit = self.dt * self.setup.compression_m / self.setup.sustain_s
            correction = np.clip(correction, -limit, limit)
        # Compression is relative to the loaded surface. A translating surface
        # carries the reference with it even at the compression limit.
        relative = elastic + self.dt * (speed - transport) + correction
        return float(
            self.dt * transport
            + np.clip(relative, -self.setup.compression_m, self.setup.compression_m)
        )

    def step_bounds(self, q):
        limit = self.setup.max_joint_speed * self.dt
        lo = np.clip(self.lower - q, -limit, limit)
        hi = np.clip(self.upper - q, -limit, limit)
        if self.phase in ("push", "hold") and self.delivered_arm_target is not None:
            # Only a joint deflected beyond one tick of the planning range
            # needs the actuator reference to maintain or recover a legal target.
            recover = (q + limit < self.lower) | (q - limit > self.upper)
            previous = self.delivered_arm_target()[recover]
            offset = previous - q[recover]
            lo[recover] = offset + np.clip(self.lower[recover] - previous, -limit, limit)
            hi[recover] = offset + np.clip(self.upper[recover] - previous, -limit, limit)
        return lo, hi

    @staticmethod
    def correct_normal_step(step, lo, hi, axis, residual):
        """Smallest joint correction for a feasible linearized normal displacement."""
        direction = np.sign(residual) * axis
        lower, upper = lo - step, hi - step
        available = direction @ np.where(direction > 0, upper, lower)
        if residual == 0 or available < abs(residual):
            return step
        delta = np.zeros_like(step)
        free = np.flatnonzero(direction)
        # Pin joints that reach a bound and distribute the residual across the rest.
        while free.size:
            row = direction[free]
            proposed = row * ((abs(residual) - direction @ delta) / (row @ row))
            bounded = np.clip(proposed, lower[free], upper[free])
            pinned = proposed != bounded
            if not pinned.any():
                delta[free] = proposed
                break
            delta[free[pinned]] = bounded[pinned]
            free = free[~pinned]
        return np.clip(step + delta, lo, hi)

    def joint_step(self, jacobian, q, error):
        # Use redundant motion to keep the arm in the measured load domain.
        # Near a boundary, the other joints remain free to track the hand.
        lo, hi = self.step_bounds(q)
        center = (self.lower + self.upper) / 2
        preferred = np.clip(self.setup.centering_gain * self.dt * (center - q), lo, hi)
        return self.solve_joint_step(jacobian, error, lo, hi, preferred)

    def solve_joint_step(self, jacobian, error, lo, hi, preferred):
        damping = self.setup.ik_damping
        matrix = np.vstack((jacobian, damping * np.eye(7)))
        rhs = np.r_[error, damping * preferred]
        # An out-of-range reference returns at its permitted slew rate.
        fixed = lo == hi
        step = lo.copy()
        if not fixed.all():
            step[~fixed] = lsq_linear(
                matrix[:, ~fixed],
                rhs - matrix[:, fixed] @ step[fixed],
                bounds=(lo[~fixed], hi[~fixed]),
                method="bvls",
            ).x
        return step
