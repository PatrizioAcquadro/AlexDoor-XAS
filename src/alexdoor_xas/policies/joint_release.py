"""A1 withdrawal learned from changes in acknowledged right-arm targets."""

import json
from pathlib import Path

import numpy as np

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.observations import observation_columns


def panel_basis(inward):
    """World-frame axes of a vertical-hinge panel, including measured tilt."""
    inward = np.asarray(inward, dtype=float)
    norm = np.linalg.norm(inward)
    if inward.shape != (3,) or not np.isfinite(norm) or norm <= 1e-9:
        raise ValueError("Missing withdrawal direction")
    normal = inward / norm
    tangent = np.cross([0, 0, 1], normal)
    if np.linalg.norm(tangent) < 0.5:
        raise ValueError("Missing horizontal withdrawal direction")
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((normal, tangent, np.cross(normal, tangent)))


def release_transport(reference_jac, live_jac, reference_frame, live_frame):
    """Map joint increments between arm postures through their local panel frames."""
    matrices = []
    for jac, frame in ((reference_jac, reference_frame), (live_jac, live_frame)):
        local = np.vstack((frame.T @ jac[:3], frame.T @ jac[3:]))
        _, singular, vh = np.linalg.svd(local, full_matrices=True)
        if singular[-1] <= 1e-6 * singular[0]:
            raise ValueError("Unsupported withdrawal Jacobian")
        # The seventh joint degree of freedom changes posture at fixed tool pose.
        null = vh[-1]
        if matrices and null @ matrices[0][-1] < 0:
            null = -null
        matrices.append(np.vstack((local, null)))
    return np.linalg.solve(matrices[1], matrices[0])


class JointRelease:
    """Evaluate a demonstrated velocity field at the arm's current target displacement."""

    def __init__(self, checkpoint, *, diagnostic_turn_deg=None):
        if diagnostic_turn_deg is not None and not 0 < diagnostic_turn_deg < 180:
            raise ValueError("Invalid diagnostic withdrawal turn")
        self.diagnostic_turn_deg = diagnostic_turn_deg
        model = json.loads(Path(checkpoint).read_text())
        self.axis = np.asarray(model["progress_axis"], dtype=float)
        self.knots = np.asarray(model["progress_rad"], dtype=float)
        self.velocity = np.asarray(model["target_velocity_rad_s"], dtype=float)
        if not (
            tuple(model["joint_names"]) == ARM_JOINTS
            and self.axis.shape == (7,)
            and np.isclose(np.linalg.norm(self.axis), 1.0)
            and self.knots.ndim == 1
            and len(self.knots) >= 2
            and self.knots[0] == 0
            and np.all(np.diff(self.knots) > 0)
            and self.velocity.shape == (len(self.knots), 7)
            and np.isfinite(self.velocity).all()
            and np.isfinite(self.knots).all()
            and np.all(self.velocity @ self.axis > 0)
        ):
            raise ValueError("Invalid joint withdrawal model")
        self.reference = model.get("withdrawal_reference")
        if self.reference is not None:
            q = np.asarray(self.reference["joint_position_rad"])
            frame = np.asarray(self.reference["frame_in_robot_base"])
            if not (
                q.shape == (7,)
                and np.isfinite(q).all()
                and frame.shape == (3, 3)
                and np.allclose(frame.T @ frame, np.eye(3), atol=1e-6)
                and np.isclose(np.linalg.det(frame), 1)
            ):
                raise ValueError("Invalid demonstrated withdrawal frame")
        self.reset()

    def reset(self):
        self.anchor = self.park = self.started_s = self.parked_s = None
        self.live_frame = self.transport = self.previous_ack = None
        self.reference_travel = np.zeros(7)

    def next_target(self, acknowledged, dt, chain=None):
        if self.park is not None:
            return self.park
        displacement = acknowledged - self.anchor
        if self.reference is not None:
            if chain is None or self.live_frame is None:
                raise ValueError("Missing observed withdrawal frame or robot kinematics")
            if self.transport is not None:
                # Advance only by the fraction actually dispatched by the joint setter.
                self.reference_travel += np.linalg.solve(
                    self.transport, acknowledged - self.previous_ack
                )
            displacement = self.reference_travel
            qs = np.stack((self.reference["joint_position_rad"] + displacement, acknowledged))
            _, jac = chain.forward(chain.array(qs))
            ref_jac, live_jac = jac.detach().cpu().numpy().astype(float)
            self.transport = release_transport(
                ref_jac,
                live_jac,
                np.asarray(self.reference["frame_in_robot_base"]),
                self.live_frame,
            )
            self.previous_ack = acknowledged.copy()
        progress = float(displacement @ self.axis)
        speed = np.array([np.interp(progress, self.knots, v) for v in self.velocity.T])
        remaining = max(0.0, self.knots[-1] - progress)
        time_to_end = remaining / (speed @ self.axis)
        if self.transport is not None:
            speed = self.transport @ speed
        if time_to_end <= dt:
            # Hold the demonstrated endpoint. A single clear depth sample can occur
            # well before this point and may not persist across subsequent frames.
            self.park = acknowledged + speed * time_to_end
            return self.park
        return acknowledged + speed * dt

    def action(self, observation, opening, io, binding):
        now = observation.time_s
        if self.anchor is None:
            ready = (
                opening.held
                if self.diagnostic_turn_deg is None
                else (opening.turn_deg is not None and opening.turn_deg >= self.diagnostic_turn_deg)
            )
            if not ready:
                return None
        if opening.last_time != now:
            raise ValueError("Missing current opening observation during withdrawal")
        evidence = io.safety.checks.contact_monitor.result
        if evidence is None or not abs(evidence.time_s - now) <= 1e-8:
            raise ValueError("Missing current contact observation during withdrawal")
        acknowledged = io.delivered_arm_target()
        if self.anchor is None:
            if evidence.status != "contact":
                return None
            if self.reference is not None:
                patch = validate_local_contact(
                    observation.estimate.local, now, generation=observation.generation
                )
                base_rotation = np.asarray(io.calibration["root_world"])[:3, :3]
                self.live_frame = base_rotation.T @ panel_basis(patch.world_pose.rot[:, 0])
            self.anchor = acknowledged.copy()
            self.started_s = now
        measured = observation_columns(observation.features, binding)["joint_position"][:7]
        target = self.next_target(acknowledged, io.dt, io.tool_fk.chain if self.reference else None)
        if self.park is not None and self.parked_s is None:
            self.parked_s = now
        return target - measured
