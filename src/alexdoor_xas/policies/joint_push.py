"""Contact-conditioned A1 behavior cloning in acknowledged joint-target coordinates."""

from pathlib import Path

import numpy as np
import torch

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.observations import observation_columns


def push_features(q, previous_target, normal, force):
    # The same observation at label time and at dispatch. Target deflection
    # retains the preload that would be lost by integrating from the encoder.
    return np.concatenate((q, previous_target - q, normal, [force]))


def predict_velocity(query, features, velocities, neighbors):
    distances = torch.cdist(query, features)
    distance, indices = distances.topk(neighbors, largest=False)
    weights = (-2 * (distance / distance[:, -1:].clamp_min(1e-8)).square()).softmax(1)
    return (weights.unsqueeze(-1) * velocities[indices]).sum(1)


class JointPush:
    def __init__(self, checkpoint):
        model = torch.load(Path(checkpoint), map_location="cuda", weights_only=True)
        self.scale, self.features, self.velocity = (
            model[k] for k in ("scale", "features", "velocity")
        )
        self.neighbors = model["neighbors"]
        if not (
            tuple(model["joint_names"]) == ARM_JOINTS
            and self.features.ndim == 2
            and self.features.shape[1] == 18
            and self.velocity.shape == (len(self.features), 7)
            and self.scale.shape == (18,)
            and (self.scale > 0).all()
            and 1 <= self.neighbors <= len(self.features)
            and all(t.isfinite().all() for t in (self.features, self.velocity, self.scale))
        ):
            raise ValueError("Invalid sensor-conditioned joint push model")

    @torch.inference_mode()
    def action(self, observation, io, binding):
        evidence = io.safety.checks.contact_monitor.result
        now = observation.time_s
        if (
            evidence is None
            or evidence.status != "contact"
            or abs(evidence.time_s - now) > 1e-8
            or evidence.normal_force_lower_n is None
        ):
            raise ValueError("Joint push requires current supported load")
        patch = validate_local_contact(
            observation.estimate.local, now, generation=observation.generation
        )
        q = observation_columns(observation.features, binding)["joint_position"][:7]
        previous = io.delivered_arm_target()
        x = push_features(q, previous, patch.world_pose.rot[:, 0], evidence.normal_force_lower_n)
        if not np.isfinite(x).all():
            raise ValueError("Invalid joint push observations")
        query = torch.as_tensor(x, device=self.scale.device, dtype=self.scale.dtype)
        velocity = predict_velocity(
            query[None] / self.scale, self.features, self.velocity, self.neighbors
        )
        return (previous - q) + io.dt * velocity[0].cpu().numpy()
