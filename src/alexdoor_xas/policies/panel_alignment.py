"""Shape learned A1 setpoints using the observed panel normal and acknowledged targets."""

import numpy as np

from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.observations import observation_columns


def lagging_yaw_step(step, previous_axis, normal, up, tolerance):
    """Reserve half the alignment range for ordinary wrist tracking."""
    # Compare signed headings in the horizontal plane. Pitch alone must not
    # trigger extra yaw, nor should the wrist follow a panel turning toward it.
    sine = up @ np.cross(previous_axis, normal)
    cosine = previous_axis @ normal - (up @ previous_axis) * (up @ normal)
    lag = np.sign(step) * np.arctan2(sine, cosine)
    return np.copysign(np.clip(lag - tolerance / 2, 0.0, abs(step)), step)


def aligned_joint_target(
    target,
    jac,
    axis,
    previous_axis,
    normal,
    radius,
    turn_step,
    lo,
    hi,
    seek_displacement=None,
    contact_lever=None,
    orientation_budget=None,
    redistribute=False,
    panel_angular_step=None,
):
    """Align the wrist while preserving learned advance and loaded fingertip motion."""
    turn = np.cross(axis, normal)
    sine = np.linalg.norm(turn)
    error = np.arctan2(sine, np.dot(axis, normal))
    before = np.arctan2(np.linalg.norm(np.cross(previous_axis, normal)), previous_axis @ normal)
    if panel_angular_step is not None and sine >= 1e-10:
        # Follow the component of panel rotation that increases tilt. The existing
        # correction, fingertip constraint and joint-rate bounds still apply.
        turn_step += max(0.0, panel_angular_step @ (turn / sine))
    deadband = radius
    if orientation_budget is not None and radius <= orientation_budget:
        # If the camera cone fits, keep the commanded center error inside
        # the part of the loaded alignment budget left by that cone.
        deadband = min(radius, orientation_budget - radius)
    correction = error - max(deadband, before - turn_step)
    delta = np.zeros_like(target)
    if correction > 0 and sine >= 1e-10:
        translation = jac[:3]
        if contact_lever is not None:
            # v_tip = v_origin + omega x r. Preserve the learned motion
            # of the contacting tip while correcting the wrist orientation.
            translation = translation + np.cross(jac[3:].T, contact_lever).T
        held = np.vstack((translation, axis @ jac[3:]))
        null = np.eye(len(target)) - np.linalg.pinv(held) @ held
        delta = null @ np.linalg.pinv(jac[3:] @ null, rcond=1e-6) @ (turn * (correction / sine))
    if seek_displacement is not None and seek_displacement @ normal >= 0:
        tangent = seek_displacement - normal * (seek_displacement @ normal)
        # Keep the requested advance and rotation. Sweeping sideways here
        # spends the bounded contact search without closing the finger gap.
        delta += np.linalg.pinv(jac, rcond=1e-6) @ np.r_[-tangent, np.zeros(3)]
    return _bounded_adjustment(target, delta, jac, lo, hi, redistribute)


def _bounded_adjustment(target, delta, jac, lo, hi, redistribute):
    moving = np.abs(delta) > 1e-12
    if not moving.any():
        return target
    room = np.where(delta > 0, hi - target, target - lo)
    scale = np.clip(np.min(room[moving] / np.abs(delta[moving])), 0, 1)
    if redistribute and scale < 1:
        from alexdoor_xas.kinematics.posture import nullspace_target_in_box

        # Move in the full tool Jacobian's kernel. This keeps the desired tip
        # velocity, tilt and roll while using the seventh joint's remaining travel.
        _, _, vh = np.linalg.svd(jac, full_matrices=True)
        candidate = nullspace_target_in_box(target + delta, vh[-1], lo, hi)
        if np.all((lo - 1e-12 <= candidate) & (candidate <= hi + 1e-12)):
            return np.clip(candidate, lo, hi)
    return target + scale * delta


def support_weak_contact(target, previous, velocity, jac, lever, normal, force, setup, dt, lo, hi):
    """Keep a lightly loaded pad moving with the hand during a learned push."""
    if force is None or not np.isfinite(force) or force >= setup.hold_force_n:
        return target
    # Compare measured and requested pad motion in the same local linearization.
    # The interval force is fresh even when the longer contact window still shows load.
    pad = jac[:3] + np.cross(jac[3:].T, lever).T
    shortfall = normal @ pad @ (dt * velocity - (target - previous))
    trim = dt * setup.normal_admittance_m_n_s * (setup.hold_force_n - max(0.0, force))
    advance = np.clip(shortfall + trim, 0.0, dt * setup.compression_m / setup.sustain_s)
    if advance <= 0:
        return target
    # Add only normal translation, preserving learned tangential motion and rotation.
    twist = np.r_[advance * normal, np.zeros(3)]
    delta = np.linalg.pinv(jac, rcond=1e-6) @ twist
    if not np.allclose(jac @ delta, twist, atol=1e-10):
        return target
    return _bounded_adjustment(target, delta, jac, lo, hi, True)


class PanelAlignment:
    def __init__(
        self,
        io,
        setup,
        *,
        contact_only=False,
        opening=None,
        panel_yaw_step=None,
        follow_only_when_lagging=False,
        support_weak_load=False,
    ):
        from alexdoor_xas.recording.b1_runtime import array

        self.io = io
        self.contact_only = contact_only
        self.opening = opening
        self.panel_yaw_step = panel_yaw_step
        self.follow_only_when_lagging = follow_only_when_lagging
        self.panel_yaw_requests = 0
        self.weak_load_setup = setup if support_weak_load else None
        self.weak_contact_updates = 0
        self.root = np.asarray(io.calibration["root_world"])[:3, :3]
        self.step = io.dt * setup.angular_speed
        self.orientation_tolerance = setup.orientation_tolerance
        self.rate = io.dt * array(io.env.velocities).reshape(7)
        self.limits = array(io.env.limits).reshape(7, 2)
        self.updates = 0
        self.paced_updates = 0
        self.max_requested_panel_yaw_step_rad = 0.0

    def __call__(self, observation, row, *, bounds=None):
        monitor = self.io.safety.checks.contact_monitor
        evidence = monitor.result
        if evidence is None or abs(evidence.time_s - observation.time_s) > 1e-8:
            return row
        if (self.contact_only or bounds is not None) and evidence.status != "contact":
            return row
        if self.opening is not None and not self.opening.hold:
            return row
        intervals = evidence.finger_separation_intervals_m
        if evidence.status != "contact" and (
            len(intervals) != 2 or min(lo for lo, _ in intervals) > monitor.config.max_seek_travel_m
        ):
            return row
        patch = validate_local_contact(
            observation.estimate.local, observation.time_s, generation=observation.generation
        )
        radius = patch.normal_rotation_bound_rad
        if radius is None:
            radius = patch.pose_support.rotation_bound_rad
        cones = [(patch.world_pose.rot[:, 0], radius)]
        if patch.normal_alignment is not None:
            cones.extend(patch.normal_alignment.cones)
        normal, radius = min(cones, key=lambda pair: pair[1])
        columns = observation_columns(observation.features, self.io.binding)
        q = columns["joint_position"][:7]
        previous = self.io.delivered_arm_target()
        lo = np.maximum(previous - self.rate, self.limits[:, 0])
        hi = np.minimum(previous + self.rate, self.limits[:, 1])
        target = np.clip(q + row, lo, hi)
        if bounds is not None:
            lo, hi = np.maximum(lo, bounds[0]), np.minimum(hi, bounds[1])
            if np.any((target < lo) | (target > hi)):
                return row
        chain = self.io.tool_fk.chain
        poses, jac = chain.forward(chain.array(np.stack((previous, target))))
        poses = poses.detach().cpu().numpy().astype(float)
        seek = evidence.status == "seeking" and not monitor.established
        normal_base = self.root.T @ normal
        lever = None
        orientation_budget = None
        panel_step = None
        if evidence.status == "contact":
            if self.panel_yaw_step is not None:
                identity = (observation.generation, patch.patch_id)
                yaw_step = self.panel_yaw_step(observation.time_s, identity)
                if self.follow_only_when_lagging:
                    yaw_step = lagging_yaw_step(
                        yaw_step,
                        poses[0, :3, 0],
                        normal_base,
                        self.root[2],
                        self.orientation_tolerance,
                    )
                self.panel_yaw_requests += int(yaw_step != 0)
                self.max_requested_panel_yaw_step_rad = max(
                    self.max_requested_panel_yaw_step_rad, abs(yaw_step)
                )
                panel_step = self.root[2] * yaw_step
            # Forward extent in the observed normal selects the leading pad
            # from the same calibrated tool-local covers as the contact monitor.
            offsets = np.concatenate(monitor.faces) @ poses[1, :3, :3].T
            lever = offsets[np.argmax(offsets @ normal_base)]
            fk_bound = monitor.config.robot_fk_rotation_bound_rad
            if fk_bound is not None:
                orientation_budget = self.orientation_tolerance - fk_bound
        jacobian = jac[1].detach().cpu().numpy().astype(float)
        adjusted = aligned_joint_target(
            target,
            jacobian,
            poses[1, :3, 0],
            poses[0, :3, 0],
            normal_base,
            radius,
            self.step,
            lo,
            hi,
            seek_displacement=poses[1, :3, 3] - poses[0, :3, 3] if seek else None,
            contact_lever=lever,
            orientation_budget=orientation_budget,
            redistribute=bounds is not None,
            panel_angular_step=panel_step,
        )
        if np.max(np.abs(adjusted - target)) > 1e-8:
            self.updates += 1
            self.paced_updates += int(bounds is not None)
        # Only the post-pacing call has bounds. Never apply this twice or during release.
        if bounds is not None and self.weak_load_setup is not None:
            supported = support_weak_contact(
                adjusted,
                previous,
                columns["joint_velocity"][:7],
                jacobian,
                lever,
                normal_base,
                evidence.interval_normal_estimate_n,
                self.weak_load_setup,
                self.io.dt,
                lo,
                hi,
            )
            self.weak_contact_updates += int(np.max(np.abs(supported - adjusted)) > 1e-8)
            adjusted = supported
        return row if np.max(np.abs(adjusted - target)) <= 1e-8 else adjusted - q
