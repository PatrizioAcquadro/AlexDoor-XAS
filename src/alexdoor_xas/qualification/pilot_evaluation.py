"""Independent learned-pilot scoring; no result is supplied to deployed control."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from alexdoor_xas.qualification.stop import a1_stop_windows_passed
from alexdoor_xas.qualification.synthetic_probe import (
    ContactLoad,
    SustainedAngle,
    retained_opening_ready,
)

REQUIRED_OPENING_FRACTION = 0.8


def pilot_task_passed(report):
    """Select the configured rollout objective for the process exit status."""
    if report.get("release_coast_time_s") is None:
        return bool(report.get("passed"))
    return bool(
        report.get("full_task_eligible")
        and report.get("recording_complete")
        and (report.get("coasting_finish") or {}).get("passed")
    )


def autonomous_opening_result(report):
    """Score sustained loaded opening independently of the subsequent release."""
    score = report["physical_evaluation"]
    target = REQUIRED_OPENING_FRACTION * score["expert_reference_deg"]
    achieved = score["controlled_opening_deg"]
    if not (np.isfinite(target) and target > 0 and np.isfinite(achieved) and achieved >= 0):
        raise ValueError("Missing valid independently scored opening")
    if not report["full_task_eligible"] or score["reference_commands"]:
        raise ValueError("Autonomous opening requires ordinary learned execution")
    return dict(
        target_deg=target,
        sustained_deg=achieved,
        passed=bool(
            score["learned_commands"] > 0
            and achieved >= target
            and not score["physical_violations"]
            and a1_stop_windows_passed(report)
        ),
    )


def coasting_finish_result(report, rows, setup, dt):
    """Score open-and-clear for an eligible ordinary learned rollout."""
    score = report["physical_evaluation"]
    if not report["full_task_eligible"] or score["reference_commands"]:
        raise ValueError("Coasting finish requires ordinary learned execution")
    return recorded_coasting_finish(report, rows, setup, dt)


def recorded_coasting_finish(report, rows, setup, dt):
    """Score a learned withdrawal from its recording, including in a mixed diagnostic."""
    score = report["physical_evaluation"]
    goal = report["observed_opening_goal_deg"]
    threshold = np.deg2rad(goal - setup.tie_deg)
    switch = report["release_switch_time_s"]
    last_contact = report.get("withdrawal_reference") == "last_confirmed_contact"
    anchor = None
    since = last = None
    cleared = recontact = False
    tail = deque(maxlen=round(setup.stabilization_window_s / dt))
    for row in rows:
        t = row["time_s"]
        if last_contact:
            if anchor is None and not row.get("valid_contact"):
                continue
        elif switch is None or t < switch - 1e-8:
            continue
        if last is not None and abs(t - last - dt) > 1e-8:
            raise ValueError("Independent coasting evaluation clock gap")
        last = t
        position = np.asarray(row["tool_position"])
        if (
            (last_contact or abs(t - switch) <= 1e-8)
            and row["valid_contact"]
            and row["learned_command"]
        ):
            anchor = (position, np.asarray(row["panel_normal"]))
        gap = row["surface_separation_m"]
        free = gap is not None and gap >= 0.01 and not any(row["native_force_n"])
        recontact |= cleared and row["loaded"]
        cleared |= free
        if not (
            free
            and anchor is not None
            and (anchor[0] - position) @ anchor[1] >= 0.01
            and row["learned_command"]
            and row["opening_angle_rad"] >= threshold
        ):
            since = None
            tail.clear()
            continue
        since = t if since is None else since
        tail.append(row)
    duration = 0.0 if since is None else last - since
    window = setup.stabilization_window_s
    physical = bool(
        duration >= setup.stabilization_min_s - 1e-8
        and len(tail) == tail.maxlen
        and abs(last - report["stop_sim_time_s"]) <= 1e-8
        and not recontact
        and not score["physical_violations"]
        and max(r["actual_joint_speed_peak_rad_s"] for r in tail)
        <= setup.max_joint_speed * dt / window
        and max(abs(r["door_speed_rad_s"]) for r in tail) <= np.deg2rad(setup.tie_deg) / window
        and np.linalg.norm(np.ptp([r["tool_position"] for r in tail], axis=0))
        <= setup.material_drift_guard_m
    )
    sensed = report["runner"]["reason"] == "observed_task_complete"
    return dict(
        goal_deg=goal,
        retained_clear_s=duration,
        physical=physical,
        sensor_complete=sensed,
        passed=physical and sensed and a1_stop_windows_passed(report),
    )


class PilotEvaluation:
    """Frozen physical criteria, controlled sustain, complete hold and commanded release.

    The caller records these rows after execution. This object has no controller,
    stop callback, policy input or access to the operational admission producer.
    """

    def __init__(
        self,
        setup,
        expert_degrees,
        control_dt,
        *,
        native_samples=2,
        require_stabilization=False,
        prescribed_material=True,
        retained_opening_hold=False,
    ):
        if not np.isfinite(expert_degrees) or expert_degrees <= 0:
            raise ValueError("Missing frozen matched expert reference")
        if not isinstance(native_samples, int) or native_samples < 1:
            raise ValueError("Invalid native physics sample count")
        self.native_samples = native_samples
        self.require_stabilization = require_stabilization
        self.prescribed_material = prescribed_material
        self.retained_opening_hold = retained_opening_hold
        self.retained_through_release = True
        self.withdrawal_origin = self.withdrawal_normal = None
        self.stabilized = False
        self.release_time = None
        self.tail = deque(maxlen=round(setup.stabilization_window_s / control_dt))
        self.setup, self.dt = setup, control_dt
        self.reference_deg = float(expert_degrees)
        self.required_angle = np.deg2rad(REQUIRED_OPENING_FRACTION * expert_degrees)
        self.load = ContactLoad(
            setup.contact_force_window_s,
            setup.loaded_force_n,
            setup.contact_gap_tolerance_m,
        )
        self.window = SustainedAngle(setup.sustain_s)
        self.hold_start = self.last_time = None
        self.hold_angles = deque(maxlen=round(setup.hold_settle_s / control_dt))
        self.hold_valid = self.released = self.release_attempted = False
        self.was_loaded = False
        self.contact_losses = self.learned_commands = self.reference_commands = 0
        self.violations = set()
        self.peak_force_n = 0.0
        self.raw_max_angle_rad = 0.0
        self.last_row = None

    def update(self, row):
        t = float(row["time_s"])
        if self.last_time is not None and not np.isclose(t - self.last_time, self.dt, atol=1e-8):
            raise ValueError("Independent evaluation clock gap")
        self.last_time = t
        force = row["native_force_n"]
        gaps = row["native_gap_m"]
        if (
            len(force) != self.native_samples
            or len(gaps) != self.native_samples
            or not np.isfinite(force).all()
        ):
            raise ValueError(
                "Missing two native physical samples"
                if self.native_samples == 2
                else "Missing declared native physical samples"
            )
        gap = max(gaps) if all(v is not None for v in gaps) else None
        loaded = self.load.update(t, float(np.mean(force)), gap)
        self.peak_force_n = max(self.peak_force_n, max(force, default=0.0))
        self.violations.update(row["physical_violations"])
        self.learned_commands += int(bool(row["learned_command"]))
        self.reference_commands += int(bool(row.get("reference_command", False)))
        commanded = bool(row["learned_command"] or row.get("reference_command", False))
        valid = bool(
            loaded
            and not row["physical_violations"]
            and row["footprint_inside"]
            and (
                not self.prescribed_material
                or (
                    row["material_error_m"] <= self.setup.position_tolerance
                    and row["material_orientation_error_rad"] <= self.setup.orientation_tolerance
                )
            )
            and commanded
        )
        angle = float(row["opening_angle_rad"])
        self.raw_max_angle_rad = max(self.raw_max_angle_rad, angle)
        # Active, physically loaded material tracking remains controlled contact;
        # uncommanded or unloaded coasting never contributes to this window.
        self.window.update(t, angle, valid)
        withdrawing = commanded and row["commanded_withdrawal"]
        if self.retained_opening_hold and self.release_attempted and not self.released and loaded:
            # An unloading command can reverse before the hand actually withdraws.
            if not self.was_loaded or not (withdrawing or row.get("release_phase", False)):
                self.contact_losses += int(not self.was_loaded)
                self.release_attempted = self.hold_valid = False
        previous_hold = self.hold_valid
        if valid and angle >= self.required_angle:
            self.hold_start = t - self.dt if self.hold_start is None else self.hold_start
            self.hold_angles.append(angle)
            if t - self.hold_start >= self.setup.hold_settle_s - 1e-9:
                if self.retained_opening_hold and not self.release_attempted:
                    self.hold_valid = retained_opening_ready(
                        self.hold_angles, self.required_angle, self.setup, self.dt
                    )
                elif not self.retained_opening_hold and (
                    self.prescribed_material
                    or np.ptp(self.hold_angles) <= np.deg2rad(self.setup.tie_deg)
                ):
                    self.hold_valid = True
        else:
            self.hold_start = None
            self.hold_angles.clear()
        if self.retained_opening_hold:
            if not self.release_attempted:
                if (
                    previous_hold
                    and self.was_loaded
                    and withdrawing
                    and row.get("release_phase", True)
                ):
                    self.release_attempted = True
                    self.hold_valid = True
                    self.withdrawal_origin = np.asarray(self.last_row["tool_position"])
                    self.withdrawal_normal = np.asarray(row["panel_normal"])
                elif not valid or angle < self.required_angle:
                    self.hold_valid = False
            if self.release_attempted and angle < self.required_angle:
                self.retained_through_release = False
        else:
            self.release_attempted |= self.hold_valid and self.was_loaded and withdrawing
        released_now = bool(
            self.hold_valid
            and self.release_attempted
            and commanded
            and not loaded
            and row["surface_separation_m"] is not None
            and row["surface_separation_m"] >= 0.01
            and row["applied_tracking_error_m"] is not None
            and row["applied_tracking_error_m"] <= self.setup.position_tolerance
            and not row["physical_violations"]
            and (
                not self.retained_opening_hold
                or (self.withdrawal_origin - row["tool_position"]) @ self.withdrawal_normal >= 0.01
            )
        )
        if self.released and loaded:
            self.violations.add("recontact_after_release")
        if released_now and not self.released:
            self.release_time = t
        self.released |= released_now
        if self.require_stabilization and self.released:
            self.tail.append(dict(row, loaded=loaded))
            self.stabilized = bool(
                t - self.release_time >= self.setup.stabilization_min_s - 1e-9
                and len(self.tail) * self.dt >= self.setup.stabilization_window_s - 1e-9
                and all(
                    (r["learned_command"] or r.get("reference_command", False))
                    and not r["physical_violations"]
                    and not r["loaded"]
                    and (self.prescribed_material or r["opening_angle_rad"] >= self.required_angle)
                    and r["surface_separation_m"] is not None
                    and r["surface_separation_m"] >= 0.01
                    for r in self.tail
                )
                and max(r["actual_joint_speed_peak_rad_s"] for r in self.tail)
                <= self.setup.max_joint_speed * self.dt / self.setup.stabilization_window_s
                and max(abs(r["door_speed_rad_s"]) for r in self.tail)
                <= np.deg2rad(self.setup.tie_deg) / self.setup.stabilization_window_s
                and np.linalg.norm(np.ptp([r["tool_position"] for r in self.tail], axis=0))
                <= self.setup.material_drift_guard_m
            )

        if (
            self.was_loaded
            and not loaded
            and not self.release_attempted
            and self.window.maximum is not None
        ):
            self.contact_losses += 1
        self.was_loaded = loaded
        self.last_row = dict(
            row, loaded=loaded, valid_contact=valid, filtered_force_n=self.load.force
        )
        return self.last_row

    def result(self):
        angle = 0.0 if self.window.maximum is None else float(self.window.maximum)
        complete = bool(
            angle >= self.required_angle
            and self.hold_valid
            and self.released
            and not self.violations
            and self.contact_losses == 0
            and self.retained_through_release
            and (not self.require_stabilization or self.stabilized)
        )
        score = dict(
            task_success=bool(self.learned_commands and not self.reference_commands and complete),
            reference_cycle_success=bool(
                self.reference_commands and not self.learned_commands and complete
            ),
            reference_commands=self.reference_commands,
            raw_max_opening_deg=float(np.rad2deg(self.raw_max_angle_rad)),
            controlled_opening_deg=float(np.rad2deg(angle)),
            expert_reference_deg=self.reference_deg,
            controlled_fraction_of_expert=float(np.rad2deg(angle) / self.reference_deg),
            hold_valid=self.hold_valid,
            stabilization_required=self.require_stabilization,
            stabilized=self.stabilized,
            released=self.released,
            release_attempted=self.release_attempted,
            contact_losses=self.contact_losses,
            learned_commands=self.learned_commands,
            peak_native_force_n=self.peak_force_n,
            physical_violations=sorted(self.violations),
        )
        if self.learned_commands and self.reference_commands:
            score["mixed_cycle_success"] = complete
        if self.retained_opening_hold:
            score.update(
                hold_criterion="retained_opening",
                retained_through_release=self.retained_through_release
                if self.release_attempted
                else None,
            )
        return score


def physical_row(
    env, door, setup, time_s, applied_goal, *, learned_command, reference_command=False
):
    """Evaluator-only extraction. Prepared geometry never returns through robot IO."""
    from alexdoor_xas.recording.b1_runtime import array

    position, quaternion = [array(v)[0] for v in env.tool_pose()]
    rotation = Rotation.from_quat(quaternion).as_matrix()
    angle = float(array(env.door.data.joint_pos)[0, 0])
    material_p, material_r = door.contact_pose(angle, setup.contact_fraction, setup.contact_height)
    force, gaps, violations = [], [], []
    for sample in env.contact_history:
        intended = [c for c in sample["contacts"] if c["category"] in ("positive", "negative")]
        force.append(float(sum(c["force_n"] for c in intended)))
        gaps.append(min((c["separation_m"] for c in intended), default=None))
        if sample["forbidden"]:
            violations.append("forbidden_contact")
    q = array(env.robot.data.joint_pos)[0]
    limits = array(env.limits)[0]
    arm = q[env.arm_ids]
    if np.any(arm < limits[:, 0] - 0.005) or np.any(arm > limits[:, 1] + 0.005):
        violations.append("joint_limit_violation")
    if any(np.max(abs(s.dq)) > setup.max_joint_speed * 1.02 for s in env.load_samples):
        violations.append("actual_joint_speed_limit")
    if max(force, default=0) > setup.force_limit_n:
        violations.append("force_limit")
    names = [
        f"{side}_WSG32_{joint}"
        for side in ("left", "right")
        for joint in ("JAW_OPENING", "JAW_FOLLOWER")
    ]
    ids, _ = env.robot.find_joints(names, preserve_order=True)
    if np.max(abs(q[ids])) > 0.001:
        violations.append("gripper_opened")
    if not np.isfinite(np.r_[q, position, rotation.ravel(), angle, force]).all():
        violations.append("invalid_physics")
    panel_rotation = door.rotation(angle)
    closed = panel_rotation.T @ (position - door.hinge) + door.hinge
    try:
        front_x, outward = door.front_surface(float(closed[1]), float(closed[2]))
        normal = panel_rotation @ (-outward / np.linalg.norm(outward))
        front = (
            panel_rotation @ (np.array([front_x, closed[1], closed[2]]) - door.hinge) + door.hinge
        )
        separation = float((front - position) @ normal)
        withdrawal = 0.0 if applied_goal is None else float((front - applied_goal.origin) @ normal)
    except ValueError:
        separation, withdrawal = None, None
    return dict(
        time_s=float(time_s),
        opening_angle_rad=abs(angle),
        door_speed_rad_s=float(array(env.door.data.joint_vel)[0, 0]),
        actual_joint_speed_peak_rad_s=max(
            (float(np.max(abs(s.dq))) for s in env.load_samples), default=0.0
        ),
        tool_position=position.tolist(),
        panel_normal=None if separation is None else normal.tolist(),
        native_force_n=force,
        native_gap_m=gaps,
        physical_violations=sorted(set(violations)),
        footprint_inside=bool(
            door.footprint_inside(
                np.concatenate(env.push_geometry.distal_faces) @ rotation.T + position,
                angle,
            )
        ),
        material_error_m=float(np.linalg.norm(position - material_p)),
        material_orientation_error_rad=float(
            Rotation.from_matrix(material_r @ rotation.T).magnitude()
        ),
        surface_separation_m=separation,
        applied_withdrawal_m=withdrawal,
        commanded_withdrawal=bool(
            applied_goal is not None
            and separation is not None
            and (position - applied_goal.origin) @ normal
            > 32 * np.finfo(np.float32).eps * max(1.0, np.linalg.norm(position))
        ),
        applied_tracking_error_m=(
            None if applied_goal is None else float(np.linalg.norm(applied_goal.origin - position))
        ),
        learned_command=bool(learned_command),
        reference_command=bool(reference_command),
    )
