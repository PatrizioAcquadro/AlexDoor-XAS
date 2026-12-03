"""A1 withdrawal learned from changes in acknowledged right-arm targets."""

import json
from pathlib import Path

import numpy as np

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.observations import observation_columns


class JointRelease:
    """Evaluate a demonstrated velocity field at the arm's current target displacement."""

    def __init__(self, checkpoint):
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
        self.reset()

    def reset(self):
        self.anchor = self.park = self.started_s = self.parked_s = None

    def next_target(self, acknowledged, dt):
        if self.park is not None:
            return self.park
        progress = float((acknowledged - self.anchor) @ self.axis)
        speed = np.array([np.interp(progress, self.knots, v) for v in self.velocity.T])
        remaining = max(0.0, self.knots[-1] - progress)
        time_to_end = remaining / (speed @ self.axis)
        if time_to_end <= dt:
            # Hold the demonstrated endpoint. A single clear depth sample can occur
            # well before this point and may not persist across subsequent frames.
            self.park = acknowledged + speed * time_to_end
            return self.park
        return acknowledged + speed * dt

    def action(self, observation, opening, io, binding):
        now = observation.time_s
        if self.anchor is None and not opening.held:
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
            self.anchor = acknowledged.copy()
            self.started_s = now
        measured = observation_columns(observation.features, binding)["joint_position"][:7]
        target = self.next_target(acknowledged, io.dt)
        if self.park is not None and self.parked_s is None:
            self.parked_s = now
        return target - measured
