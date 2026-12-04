"""Shape learned A1 setpoints using the observed panel normal and acknowledged targets."""

import numpy as np

from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.observations import observation_columns


def aligned_joint_target(target, jac, axis, previous_axis, normal, radius, turn_step, lo, hi):
    """Keep learned translation and roll, steering only resolved tool-axis error."""
    turn = np.cross(axis, normal)
    sine = np.linalg.norm(turn)
    error = np.arctan2(sine, np.dot(axis, normal))
    before = np.arctan2(np.linalg.norm(np.cross(previous_axis, normal)), previous_axis @ normal)
    correction = error - max(radius, before - turn_step)
    if correction <= 0 or sine < 1e-10:
        return target
    # The last held coordinate is spin about the tool axis. Solve for the
    # smallest joint correction that preserves these four instantaneous rates.
    held = np.vstack((jac[:3], axis @ jac[3:]))
    null = np.eye(len(target)) - np.linalg.pinv(held) @ held
    delta = null @ np.linalg.pinv(jac[3:] @ null, rcond=1e-6) @ (turn * (correction / sine))
    moving = np.abs(delta) > 1e-12
    if not moving.any():
        return target
    room = np.where(delta > 0, hi - target, target - lo)
    scale = np.clip(np.min(room[moving] / np.abs(delta[moving])), 0, 1)
    return target + scale * delta


class PanelAlignment:
    def __init__(self, io, setup):
        from alexdoor_xas.recording.b1_runtime import array

        self.io = io
        self.root = np.asarray(io.calibration["root_world"])[:3, :3]
        self.step = io.dt * setup.angular_speed
        self.rate = io.dt * array(io.env.velocities).reshape(7)
        self.limits = array(io.env.limits).reshape(7, 2)
        self.updates = 0

    def __call__(self, observation, row):
        monitor = self.io.safety.checks.contact_monitor
        evidence = monitor.result
        if evidence is None or abs(evidence.time_s - observation.time_s) > 1e-8:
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
        q = observation_columns(observation.features, self.io.binding)["joint_position"][:7]
        previous = self.io.delivered_arm_target()
        lo = np.maximum(previous - self.rate, self.limits[:, 0])
        hi = np.minimum(previous + self.rate, self.limits[:, 1])
        target = np.clip(q + row, lo, hi)
        chain = self.io.tool_fk.chain
        poses, jac = chain.forward(chain.array(np.stack((previous, target))))
        axes = poses[:, :3, 0].detach().cpu().numpy().astype(float)
        adjusted = aligned_joint_target(
            target,
            jac[1].detach().cpu().numpy().astype(float),
            axes[1],
            axes[0],
            self.root.T @ normal,
            radius,
            self.step,
            lo,
            hi,
        )
        if np.max(np.abs(adjusted - target)) <= 1e-8:
            return row
        self.updates += 1
        return adjusted - q
