"""A1 withdrawal learned from changes in acknowledged right-arm targets."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.perception.admission import rotational_travel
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


@dataclass
class WithdrawalFeedback:
    measured_q: np.ndarray
    fingertips: np.ndarray
    normal: np.ndarray
    rotation_bound: float
    joint_rates: np.ndarray
    velocity_forecast: np.ndarray | None = None
    supported_preload: bool = False

    def available_rates(self, direction):
        rates = self.joint_rates
        if self.velocity_forecast is not None:
            if not np.isfinite(self.velocity_forecast).all():
                raise ValueError("Missing encoder velocity during withdrawal")
            directed = self.velocity_forecast * np.sign(direction)
            rates = np.maximum(0, rates - np.maximum(0, directed - rates))
        return rates

    def step_duration(self, dt, speed, jacobian, target_pose, measured_pose):
        """Advance on the learned path when a measured finger has outrun its rest target."""
        offsets = self.fingertips @ target_pose[:3, :3].T
        lead = (
            offsets
            - self.fingertips @ measured_pose[:3, :3].T
            + target_pose[:3, 3]
            - measured_pose[:3, 3]
        )
        linear, angular = np.split(jacobian @ speed, 2)
        velocity = linear + np.cross(angular, offsets)
        inward = lead @ self.normal + rotational_travel(
            np.linalg.norm(lead, axis=1), self.rotation_bound
        )
        outward_rate = -velocity @ self.normal - rotational_travel(
            np.linalg.norm(velocity, axis=1), self.rotation_bound
        )
        duration = dt
        if np.all(outward_rate > 0):
            duration += max(0.0, float(np.max(inward / outward_rate)))
        moving = speed != 0
        if moving.any():
            rates = self.available_rates(speed)
            duration = min(duration, float(np.min(dt * rates[moving] / abs(speed[moving]))))
        return duration

    def unload_preload(self, acknowledged, step, dt, chain, poses, progress_axis, remaining):
        """Test the learned step from the encoders when the push target still biases it inward."""
        nominal = acknowledged + step
        desired = self.measured_q - acknowledged + step
        limit = dt * self.available_rates(desired)
        candidate = acknowledged + np.clip(desired, -limit, limit)
        bounds = chain.limits.detach().cpu().numpy()
        candidate = np.clip(candidate, bounds[:, 0], bounds[:, 1])
        if not 0 < (candidate - acknowledged) @ progress_axis < remaining:
            return nominal
        targets, _ = chain.forward(chain.array(np.stack([nominal, candidate])), with_jacobian=False)
        nominal_pose, candidate_pose = targets.detach().cpu().numpy().astype(float)
        previous, measured = poses

        def retreat(start, end):
            dx = self.fingertips @ (end[:3, :3] - start[:3, :3]).T + end[:3, 3] - start[:3, 3]
            uncertainty = rotational_travel(np.linalg.norm(dx, axis=1), self.rotation_bound)
            return np.min(-dx @ self.normal - uncertainty - 1e-9)

        if retreat(measured, nominal_pose) > 0 or retreat(previous, candidate_pose) <= 0:
            return nominal
        # With confirmed load, the setter can unwind compression over several ticks.
        # The contact monitor checks the delivered command before recognizing unloading.
        if retreat(measured, candidate_pose) > 0 or (
            self.supported_preload and retreat(nominal_pose, candidate_pose) > 0
        ):
            return candidate
        return nominal


class JointRelease:
    """Evaluate a demonstrated velocity field at the arm's current target displacement."""

    def __init__(
        self,
        checkpoint,
        *,
        diagnostic_turn_deg=None,
        track_measured_fingers=False,
        compensate_preload=False,
    ):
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
        self.track_measured_fingers = track_measured_fingers
        if compensate_preload and not track_measured_fingers:
            raise ValueError("Withdrawal preload compensation requires measured finger tracking")
        self.compensate_preload = compensate_preload
        if track_measured_fingers and self.reference is None:
            raise ValueError("Measured withdrawal requires a panel-relative release model")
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
        self.previous_velocity = None
        self.reference_travel = np.zeros(7)

    def next_target(self, acknowledged, dt, chain=None, feedback=None):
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
            qs = [self.reference["joint_position_rad"] + displacement, acknowledged]
            if feedback is not None:
                qs.append(feedback.measured_q)
            poses, jac = chain.forward(chain.array(np.stack(qs)))
            ref_jac, live_jac = jac[:2].detach().cpu().numpy().astype(float)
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
        control_dt = dt
        if self.transport is not None:
            speed = self.transport @ speed
            if feedback is not None:
                target_pose, measured_pose = poses[1:].detach().cpu().numpy().astype(float)
                dt = feedback.step_duration(dt, speed, live_jac, target_pose, measured_pose)
        if time_to_end <= dt:
            # Hold the demonstrated endpoint. A single clear depth sample can occur
            # well before this point and may not persist across subsequent frames.
            self.park = acknowledged + speed * time_to_end
            return self.park
        if feedback is not None and self.compensate_preload:
            return feedback.unload_preload(
                acknowledged,
                speed * dt,
                control_dt,
                chain,
                (target_pose, measured_pose),
                np.linalg.solve(self.transport.T, self.axis),
                remaining,
            )
        return acknowledged + speed * dt

    def action(self, observation, opening, io, binding):
        now = observation.time_s
        if self.anchor is None:
            ready = (
                (opening.held or getattr(opening, "coast_ready", False))
                if self.diagnostic_turn_deg is None
                else (opening.turn_deg is not None and opening.turn_deg >= self.diagnostic_turn_deg)
            )
            if not ready:
                return None
        if opening.last_time != now:
            raise ValueError("Missing current opening observation during withdrawal")
        monitor = io.safety.checks.contact_monitor
        evidence = monitor.result
        if evidence is None or not abs(evidence.time_s - now) <= 1e-8:
            raise ValueError("Missing current contact observation during withdrawal")
        acknowledged = io.delivered_arm_target()
        if self.anchor is None and evidence.status != "contact":
            return None
        columns = observation_columns(observation.features, binding)
        measured = columns["joint_position"][:7]
        # A fresh depth frame can show clearance before the arm finishes withdrawing.
        # Keep tracking the measured fingers while the acknowledged retreat is active.
        track = (
            self.track_measured_fingers
            and self.park is None
            and (
                evidence.status in ("contact", "unloading")
                or (evidence.status == "separated" and monitor.elastic_unloading)
            )
        )
        feedback = None
        if not track:
            self.previous_velocity = None
        if self.reference is not None and (self.anchor is None or track):
            patch = validate_local_contact(
                observation.estimate.local, now, generation=observation.generation
            )
            base_rotation = np.asarray(io.calibration["root_world"])[:3, :3]
            panel_normal = patch.world_pose.rot[:, 0]
            if self.anchor is None:
                self.live_frame = base_rotation.T @ panel_basis(panel_normal)
            if track:
                from alexdoor_xas.recording.b1_runtime import array

                velocity = columns["joint_velocity"][:7]
                forecast = (
                    velocity
                    if self.previous_velocity is None
                    else (velocity + (velocity - self.previous_velocity))
                )
                self.previous_velocity = velocity.copy()
                feedback = WithdrawalFeedback(
                    measured,
                    np.concatenate(monitor.faces),
                    base_rotation.T @ panel_normal,
                    patch.pose_support.rotation_bound_rad,
                    array(io.env.velocities).reshape(7),
                    forecast,
                    supported_preload=evidence.status == "contact"
                    and not monitor.elastic_unloading,
                )
        if self.anchor is None:
            self.anchor = acknowledged.copy()
            self.started_s = now
        target = self.next_target(
            acknowledged, io.dt, io.tool_fk.chain if self.reference else None, feedback
        )
        if self.park is not None and self.parked_s is None:
            self.parked_s = now
        return target - measured
