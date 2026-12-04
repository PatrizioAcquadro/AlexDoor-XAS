"""Local behavior cloning of A1 targets conditioned on the observed contact patch."""

import numpy as np
import torch

from alexdoor_xas.assets.identity import RobotAssetRef, assert_checkpoint_runtime_compatible
from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.joint_push import predict_velocity
from alexdoor_xas.policies.observations import observation_columns


def approach_features(q, dq, previous, patch_offset, normal, axis):
    # The normal component describes closing. The other two components retain
    # which point on the plane the camera selected, even while the door is closed.
    return np.concatenate((q, previous - q, dq, patch_offset, normal - axis), axis=-1)


def feature_scale(x):
    # Each physical vector shares a scale so numerical noise on one nearly
    # constant axis cannot dominate nearest-neighbor selection.
    groups = x.split((7, 7, 7, 3, 3) if x.shape[1] == 27 else (7, 7, 7), dim=1)
    return torch.cat([g.std(0).norm().clamp_min(1e-5).expand(g.shape[1]) for g in groups])


class JointApproach:
    def __init__(self, checkpoint, asset, dt):
        m = torch.load(checkpoint, map_location="cuda", weights_only=True)
        assert_checkpoint_runtime_compatible(RobotAssetRef.from_dict(m["robot_asset"]), asset)
        self.features, self.scale = m["features"], m["scale"]
        self.endpoint = m["format"] == "observed-joint-approach-endpoint-v1"
        self.labels = m["target"] if self.endpoint else m["velocity"]
        self.center = m["center"]
        self.neighbors = m["neighbors"]
        self.use_patch = m["use_patch"]
        width = 27 if self.use_patch else 21
        if not (
            (self.endpoint or m["format"] == "observed-joint-approach-v1")
            and tuple(m["joint_names"]) == ARM_JOINTS
            and abs(m["dt"] - dt) < 1e-9
            and self.features.ndim == 2
            and self.features.shape[1] == width
            and self.labels.shape == (len(self.features), 7)
            and self.scale.shape == self.center.shape == (width,)
            and (self.scale > 0).all()
            and 1 <= self.neighbors <= len(self.features)
            and all(
                t.isfinite().all() for t in (self.features, self.scale, self.labels, self.center)
            )
        ):
            raise ValueError("Invalid learned joint approach")

    @torch.inference_mode()
    def action(self, observation, io, binding):
        columns = observation_columns(observation.features, binding)
        q, dq = (columns[key][:7] for key in ("joint_position", "joint_velocity"))
        previous = io.delivered_arm_target()
        patch = validate_local_contact(
            observation.estimate.local, observation.time_s, generation=observation.generation
        )
        pose = io.tool_pose()
        x = approach_features(
            q,
            dq,
            previous,
            patch.world_pose.origin - pose.origin,
            patch.world_pose.rot[:, 0],
            pose.rot[:, 0],
        )
        if not np.isfinite(x).all():
            raise ValueError("Missing measured joint approach inputs")
        query = torch.as_tensor(
            x[: len(self.scale)], device=self.scale.device, dtype=self.scale.dtype
        )
        prediction = (
            predict_velocity(
                (query[None] - self.center) / self.scale, self.features, self.labels, self.neighbors
            )[0]
            .cpu()
            .numpy()
        )
        increment = (prediction - previous) / 6 if self.endpoint else io.dt * prediction
        return (previous - q) + increment
