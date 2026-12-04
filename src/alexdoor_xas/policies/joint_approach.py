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


class ApproachPhaseFilter:
    """Causal forward filter over the ordered states of ordinary teacher approaches."""

    def __init__(self, lengths, bandwidth, features, targets):
        if (
            not lengths
            or any(type(n) is not int or n < 3 for n in lengths)
            or sum(lengths) != len(features)
            or targets.shape != (len(features), 7)
            or not np.isfinite(bandwidth)
            or bandwidth <= 0
        ):
            raise ValueError("Invalid phase-conditioned approach support")
        self.bandwidth = bandwidth
        self.features, self.targets = features, targets
        self.starts = torch.as_tensor(np.cumsum([0, *lengths[:-1]]), device=features.device)
        offset = torch.cat([torch.arange(n, device=features.device) for n in lengths])
        remaining = torch.cat(
            [torch.arange(n - 1, -1, -1, device=features.device) for n in lengths]
        )
        # Incoming probabilities for each state. The final state absorbs
        # advances past the end. No transition can cross an episode boundary.
        self.stay = torch.where(remaining == 0, 1.0, 0.25).log()
        self.one = torch.where(remaining == 0, 0.75, 0.5).log().masked_fill(offset == 0, -torch.inf)
        self.two = torch.full_like(features[:, 0], np.log(0.25)).masked_fill(offset < 2, -torch.inf)
        self.reset()

    def reset(self):
        self.log_probability = None

    def predict(self, observation):
        # Each control tick can stay at a state or advance by one or two
        # recorded commands. Discard transitions across episode boundaries.
        if self.log_probability is None:
            prior = torch.full_like(self.features[:, 0], -torch.inf)
            prior[self.starts] = -np.log(len(self.starts))
        else:
            p = self.log_probability
            prior = torch.logaddexp(p + self.stay, p.roll(1) + self.one)
            prior = torch.logaddexp(prior, p.roll(2) + self.two)
        error = (self.features - observation).square().sum(1)
        self.log_probability = (prior - error / (2 * self.bandwidth**2)).log_softmax(0)
        return self.log_probability.exp() @ self.targets


class JointApproach:
    def __init__(self, checkpoint, asset, dt):
        m = torch.load(checkpoint, map_location="cuda", weights_only=True)
        assert_checkpoint_runtime_compatible(RobotAssetRef.from_dict(m["robot_asset"]), asset)
        self.features, self.scale = m["features"], m["scale"]
        phase_model = m["format"] == "observed-joint-approach-phase-v1"
        self.phase_target = m.get("phase_target", "setpoint")
        self.endpoint = m["format"] == "observed-joint-approach-endpoint-v1"
        self.labels = m["target"] if self.endpoint or phase_model else m["velocity"]
        self.center = m["center"]
        self.neighbors = m.get("neighbors")
        self.use_patch = m["use_patch"]
        width = 27 if self.use_patch else 21
        if not (
            (phase_model or self.endpoint or m["format"] == "observed-joint-approach-v1")
            and self.phase_target in ("setpoint", "increment")
            and tuple(m["joint_names"]) == ARM_JOINTS
            and abs(m["dt"] - dt) < 1e-9
            and self.features.ndim == 2
            and self.features.shape[1] == width
            and self.labels.shape == (len(self.features), 7)
            and self.scale.shape == self.center.shape == (width,)
            and (self.scale > 0).all()
            and (phase_model or 1 <= self.neighbors <= len(self.features))
            and all(
                t.isfinite().all() for t in (self.features, self.scale, self.labels, self.center)
            )
        ):
            raise ValueError("Invalid learned joint approach")
        self.phase = (
            ApproachPhaseFilter(m["lengths"], m["bandwidth"], self.features, self.labels)
            if phase_model
            else None
        )

    def reset(self):
        if self.phase is not None:
            self.phase.reset()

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
        query = (query - self.center) / self.scale
        if self.phase is not None:
            target = self.phase.predict(query).cpu().numpy()
            if self.phase_target == "increment":
                target = previous + target
            return target - q
        prediction = (
            predict_velocity(query[None], self.features, self.labels, self.neighbors)[0]
            .cpu()
            .numpy()
        )
        increment = (prediction - previous) / 6 if self.endpoint else io.dt * prediction
        return (previous - q) + increment
