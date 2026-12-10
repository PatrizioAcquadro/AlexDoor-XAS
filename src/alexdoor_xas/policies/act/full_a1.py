"""One sensor-conditioned ACT with measured A1 feedback on every dispatch."""

from collections import deque

import numpy as np
import torch

from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.assets.identity import RobotAssetRef, assert_checkpoint_runtime_compatible
from alexdoor_xas.dataset.full_a1 import (
    DT,
    HORIZON,
    LAGS,
    features,
    inspection_depth,
    motion_features,
)
from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.policies.act.config import ActModelCfg
from alexdoor_xas.policies.act.model import ACTModel
from alexdoor_xas.policies.act.posture import PostureACT, posture_query
from alexdoor_xas.policies.rollout import B1Runner
from alexdoor_xas.recording.b1 import as_numpy


class FullTaskHistory:
    def __init__(self, static_time):
        self.static_time = static_time
        self.positions = deque(maxlen=max(LAGS) + 1)
        self.reset()

    def reset(self):
        self.positions.clear()
        self.travel = 0.0
        self.initial_offset = None
        self.depth = self.last = self.generation = self.velocity = None

    def append(self, sensor, generation):
        t = float(sensor["time_s"])
        if (
            not np.isfinite(t)
            or self.last is not None
            and (abs(t - self.last - DT) > 1e-8 or generation != self.generation)
        ):
            raise ValueError("Discontinuous A1 observations")
        self.last, self.generation = t, generation
        q = as_numpy(sensor["joint_position"])[:7].astype(float)
        if self.positions:
            self.travel += np.linalg.norm(q - self.positions[-1])
        self.positions.append(q)
        self.velocity = as_numpy(sensor["joint_velocity"])[:7].astype(float)
        if abs(t - self.static_time) < 1e-9:
            self.depth = inspection_depth(
                as_numpy(sensor["depth_m"]), as_numpy(sensor["valid_depth"])
            )

    def snapshot(self, now, generation, previous, geometry=None):
        if (
            self.last != now
            or generation != self.generation
            or self.depth is None
            or len(self.positions) <= max(LAGS)
        ):
            raise ValueError("Missing current measured history or inspection")
        q = self.positions[-1]
        history = [self.positions[-1 - lag] for lag in LAGS]
        x = features(q, self.velocity, previous, history, self.depth)
        if geometry is not None:
            if self.initial_offset is None:
                self.initial_offset = geometry[:3].copy()
            x = np.concatenate([x, motion_features(self.travel, self.initial_offset, geometry)])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite A1 inputs")
        return dict(
            obs=dict(measured=x),
            decision_time_s=now,
            image_times=np.array([[self.static_time]]),
            robot_times=np.array([[[now], [now]]]),
        )


def limit_setpoint(delta, measured, previous, bounds):
    """Saturate outward requests without forcing a return from an outlying reset."""
    lower, upper = bounds
    return np.clip(
        delta, np.minimum(lower, previous) - measured, np.maximum(upper, previous) - measured
    )


def feedback_input(x, center, spread):
    """Encode local changes in the acknowledged targets at several angular scales."""
    ack = x[..., :7] + x[..., 14:21]
    angles = torch.cat([ack * f for f in (8, 32, 96)], dim=-1)
    return torch.cat(((x - center) / spread, angles.sin(), angles.cos()), dim=-1)


class FullTaskACT:
    action_space = A1_JOINT_DELTA
    n_action_steps = 1

    def __init__(self, checkpoint, binding, robot_asset, delivered_target, tool_pose=None):
        payload = torch.load(checkpoint, map_location="cuda:0", weights_only=True)
        self.binding, self.robot_asset = binding, RobotAssetRef.from_dict(payload["robot"])
        assert_checkpoint_runtime_compatible(self.robot_asset, robot_asset)
        cfg = ActModelCfg(**payload["cfg"])
        self.posture = payload["format"] == "full-a1-act-v4"
        self.feedback = payload["format"] == "full-a1-act-v3"
        self.geometry = self.posture or self.feedback or payload["format"] == "full-a1-act-v2"
        self.tool_pose = tool_pose
        if (
            not self.geometry and payload["format"] != "full-a1-act-v1"
        ) or cfg.chunk_size != HORIZON:
            raise ValueError("Expected a full-cycle A1 checkpoint")
        self.scale = payload["scale"]
        if self.posture:
            self.model = PostureACT(payload["state"]["keys"], cfg).cuda().eval()
        else:
            self.center, self.spread = payload["center"], payload["spread"]
            width = payload["state"]["obs_proj.weight"].shape[1]
            self.model = ACTModel(width, 7, cfg).cuda().eval()
        self.model.load_state_dict(payload["state"])
        self.history = FullTaskHistory(binding.config["inspection"]["waypoints"][-1][0])
        self.delivered_target = delivered_target
        self.target_bounds = None
        self.limited_predictions = 0
        self.pending = deque()

    def reset(self, seed=0):
        self.history.reset()
        self.limited_predictions = 0
        self.pending.clear()

    @torch.inference_mode()
    def predict(self, snapshot):
        x = snapshot["obs"]["measured"]
        if not self.pending:
            obs = torch.as_tensor(x, device=self.scale.device, dtype=torch.float32)
            if self.posture:
                increments = self.model.increments(posture_query(obs)[None], self.scale)[0]
            else:
                inputs = (
                    feedback_input(obs, self.center, self.spread)
                    if self.feedback
                    else (obs - self.center) / self.spread
                )
                increments = self.model.predict(inputs[None])[0, :1] * self.scale
            self.pending.extend(increments.cpu().numpy())
        # The plan contains target increments. Rebase each one on the actual
        # receipt and current encoders, including after intervening clipping.
        action = x[14:21] + self.pending.popleft()
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Invalid full-task A1 action")
        return action[None]

    def chunk_source(self, observe, *, temporal_ensemble=False, n_action_steps=None):
        if temporal_ensemble or n_action_steps != 1:
            raise ValueError("Full-task ACT requires current encoder feedback for every row")

        def source(observation):
            geometry = None
            if self.geometry:
                patch = validate_local_contact(
                    observation.estimate.local,
                    observation.time_s,
                    generation=observation.generation,
                )
                pose = self.tool_pose()
                geometry = np.concatenate(
                    (
                        patch.world_pose.origin - pose.origin,
                        patch.world_pose.rot[:, 0],
                        pose.rot[:, 0],
                    )
                )
            snapshot = self.history.snapshot(
                observation.time_s, observation.generation, self.delivered_target(), geometry
            )
            action = self.predict(snapshot)
            if self.target_bounds is None:
                return action
            x = snapshot["obs"]["measured"]
            limited = limit_setpoint(action, x[:7], x[:7] + x[14:21], self.target_bounds)
            self.limited_predictions += int(not np.array_equal(limited, action))
            return limited

        return source


def full_task_runner(checkpoint, observer, io, motion, *, max_speed=None):
    if abs(io.dt - DT) > 1e-9:
        raise ValueError("Expected the A1 training control clock")
    policy = FullTaskACT(
        checkpoint, observer.binding, io.robot_asset, io.delivered_arm_target, io.tool_pose
    )
    if max_speed is not None:
        # The loaded bounds already include acceleration and stopping travel.
        # Allow one tick of joint motion, as in the shared planning bounds.
        lower, upper = motion.loaded_position_bounds()
        reserve = max_speed * io.dt
        bounds = np.stack([lower + reserve, upper - reserve])
        if not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any() or reserve <= 0:
            raise ValueError("Invalid calibrated A1 setpoint range")
        policy.target_bounds = bounds
    update = observer.update

    def measured(sensor):
        observation = update(sensor)
        policy.history.append(sensor, observation.generation)
        return observation

    observer.update = measured
    return B1Runner(policy, observer, io, n_action_steps=1, admission_source=motion)
