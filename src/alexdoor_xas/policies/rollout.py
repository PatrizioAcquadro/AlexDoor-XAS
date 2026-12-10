"""Observed B1 action dispatch and bounded rollout, independent of simulator imports."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from alexdoor_xas.action.b1 import (
    ACTION_DIMS,
    Segment,
    SegmentMotion,
    StageSequence,
    apply_pose_delta,
    checked_pose,
    finite_vector,
)
from alexdoor_xas.action.frames import frame_delta_to_world
from alexdoor_xas.action.spaces import A1_JOINT_DELTA, A3_OBJ_REL_EE_DELTA, A4_OBJ_CENTRIC_CHUNK
from alexdoor_xas.assets.identity import assert_checkpoint_runtime_compatible
from alexdoor_xas.perception.admission import ActionAdmission, require_current_admission
from alexdoor_xas.perception.contracts import (
    LEGACY_FULL_STATE,
    OPERATIONAL_V1,
    geometry_profile,
    same_pose,
    validate_local_contact,
    validate_reference,
)
from alexdoor_xas.policies.common.b1_contract import PilotBinding
from alexdoor_xas.policies.observations import (
    observation_columns,
    require_estimate,
    require_features,
)


@dataclass(frozen=True)
class Command:
    kind: str  # joints, delta, pose
    value: object
    stage: str | None = None
    admission: ActionAdmission | None = None
    normal_reference_only: bool = False  # Explicit teacher force-admittance command.


class ActionAdapter:
    """Transform only model predictions; no expert, surface target or success angle."""

    def __init__(self, space, max_age_s, *, profile=LEGACY_FULL_STATE, source="policy"):
        if space not in ACTION_DIMS:
            raise ValueError("Unknown B1 action space")
        self.space, self.max_age_s = space, max_age_s
        if profile not in (LEGACY_FULL_STATE, OPERATIONAL_V1) or source not in (
            "policy",
            "diagnostic",
        ):
            raise ValueError("Unknown adapter profile/source")
        self.profile, self.source = profile, source
        self.reset()

    def reset(self):
        self.sequence = StageSequence()
        self.motion = None
        self.tick = 0
        self.done = False
        self.admission = None
        self.blocked = False

    def interpret(self, action, *, estimate=None):
        """Decode a primitive representation only; the result carries no admission.

        A1/A2 use robot/world coordinates. Only A3 needs a supplied hinge frame.
        A4 retains its separate segment state machine and execution checks.
        """
        if self.space == A4_OBJ_CENTRIC_CHUNK:
            raise ValueError("A4 requires segment execution context")
        row = finite_vector(action, ACTION_DIMS[self.space]).copy()
        if self.space == A1_JOINT_DELTA:
            return Command("joints", row)
        if self.space == A3_OBJ_REL_EE_DELTA:
            checked_pose(getattr(estimate, "frame", None))
            row = frame_delta_to_world(row, estimate.frame)
        return Command("delta", row)

    def admit(self, observation, tool, action, admission):
        if self.motion is not None:
            if admission is not None and admission is not self.admission:
                raise ValueError("Cannot replace an executing action admission")
            admission = self.admission
        if admission is None:
            raise ValueError("Missing explicit operational action admission")
        require_current_admission(admission, observation.estimate, observation.time_s)
        state = (
            admission.estimate.local
            if admission.local_evidence is not None
            else admission.estimate.operational
        )
        if observation.generation != state.generation:
            raise ValueError("Action admission episode generation mismatch")
        if admission.local_evidence is None:
            validate_reference(
                observation.estimate,
                observation.time_s,
                self.max_age_s,
                generation=observation.generation,
            )
        proposal = admission.proposal
        if (
            proposal.action_space != self.space
            or proposal.source != self.source
            or (admission.provisional and self.source != "diagnostic")
        ):
            raise ValueError("Action admission source/space mismatch")
        if self.motion is None:
            row = finite_vector(action, ACTION_DIMS[self.space])
            if not np.allclose(row, proposal.action, atol=1e-8, rtol=0):
                raise ValueError("Command differs from admitted action")
            if not same_pose(tool, proposal.world_poses[0]):
                raise ValueError("Tool differs from admitted initial pose")
        self.admission = admission

    def require_goal(self, observation, index, goal=None):
        proposal = self.admission.proposal
        if index >= len(proposal.times_s) or not np.isclose(
            observation.time_s, proposal.times_s[index - 1], atol=1e-8, rtol=0
        ):
            raise ValueError("Command differs from admitted schedule")
        if goal is not None and not same_pose(goal, proposal.world_poses[index]):
            raise ValueError("Command differs from admitted world trajectory")

    def command(self, observation, tool, *, action=None, remaining_ticks, admission=None):
        if self.blocked:
            raise ValueError("Operational adapter stop requires explicit reset")
        try:
            return self._command(
                observation,
                tool,
                action=action,
                remaining_ticks=remaining_ticks,
                admission=admission,
            )
        except (ValueError, TypeError, AttributeError, IndexError):
            if self.profile == OPERATIONAL_V1:
                self.blocked = True
                self.motion = self.admission = None
            raise

    def _command(self, observation, tool, *, action, remaining_ticks, admission):
        if self.done:
            raise ValueError("Action after predicted termination")
        if observation.geometry_profile != self.profile:
            raise ValueError("Observation/adapter geometry profile mismatch")
        if self.profile == LEGACY_FULL_STATE:
            if admission is not None or not observation.valid:
                raise ValueError(f"Invalid observed input: {observation.reason}")
            require_estimate(observation.estimate, observation.time_s, self.max_age_s)
        else:
            local = (
                admission is not None
                and admission.estimate is not None
                and admission.local_evidence is not None
            )
            if not observation.features_available or (
                self.source == "policy" and not observation.valid and not local
            ):
                raise ValueError(f"Invalid observed input: {observation.reason}")
            self.admit(observation, tool, action, admission)
        if self.space != A4_OBJ_CENTRIC_CHUNK:
            decoded = self.interpret(action, estimate=observation.estimate)
            row = decoded.value
            if self.profile == OPERATIONAL_V1 and len(self.admission.proposal.world_poses) != 2:
                raise ValueError("Primitive admission requires one control interval")
            if self.space == A1_JOINT_DELTA:
                if self.profile == OPERATIONAL_V1:
                    self.require_goal(observation, 1)
                return Command("joints", row, admission=self.admission)
            if self.profile == OPERATIONAL_V1:
                self.require_goal(observation, 1, apply_pose_delta(tool, row))
            return Command("delta", row, admission=self.admission)
        if self.motion is None:
            segment = Segment.decode(action, remaining_ticks=remaining_ticks)
            if self.profile == OPERATIONAL_V1 and (
                len(self.admission.proposal.world_poses) != segment.ticks + 1
                or segment.stage in ("contact", "push", "hold")
                and not self.admission.proposal.loaded
            ):
                raise ValueError("A4 admission duration/load mismatch")
            self.sequence.accept(segment)
            reference = (
                self.admission.estimate if self.profile == OPERATIONAL_V1 else observation.estimate
            )
            self.motion = SegmentMotion.start(
                segment, tool, reference.frame, reference.signed_angle
            )
            self.tick = 0
        elif action is not None:
            raise ValueError("Cannot replace an executing A4 segment")
        self.tick += 1
        hinge = (
            self.admission.estimate.frame
            if self.profile == OPERATIONAL_V1
            else observation.estimate.frame
        )
        goal = self.motion.goal(self.tick, hinge)
        if self.profile == OPERATIONAL_V1:
            self.require_goal(observation, self.tick, goal)
        command = Command("pose", goal, self.motion.segment.stage, self.admission)
        if self.tick == self.motion.segment.ticks:
            self.done = self.motion.segment.end_episode
            self.motion = None
        return command


@dataclass(frozen=True)
class RolloutResult:
    reason: str
    control_steps: int
    predicted_complete: bool = False  # not task success or physical qualification


class MatchedReplay:
    """Recorded action source for matched replay diagnostics, never a learned policy.

    A3/A4 are still transformed through the live observer. Recorded geometry is
    not supplied to the adapter. The caller labels results as replay diagnostics.
    """

    def __init__(self, dataset, episode_id, *, absolute_joint_targets=False):
        if absolute_joint_targets and dataset.action_space != A1_JOINT_DELTA:
            raise ValueError("Absolute joint references require A1")
        self.absolute_joint_targets = absolute_joint_targets
        self.record = dataset.by_id(episode_id)
        self.binding, self.robot_asset = dataset.binding, dataset.robot_asset
        self.action_space = dataset.action_space
        self.control_ticks = (
            int(self.record.actions[:, 15].sum())
            if self.action_space == A4_OBJ_CENTRIC_CHUNK
            else len(self.record.actions)
        )
        self.reset()

    def reset(self, seed=0):
        self.index = 0
        self.start_time = None

    def chunk_source(self, observe, *, temporal_ensemble=False, n_action_steps=None):
        if temporal_ensemble or n_action_steps is not None:
            raise ValueError("Matched replay consumes exactly one recorded row at a time")

        def source(observation):
            if self.index >= len(self.record.actions):
                raise ValueError("Matched replay exhausted its recorded commands")
            if self.start_time is None:
                self.start_time = observation.time_s
            expected = self.record.times[self.index] - self.record.times[0]
            if not np.isclose(observation.time_s - self.start_time, expected, atol=1e-7, rtol=0):
                raise ValueError("Matched replay action timing differs from the recording")
            row = self.record.actions[self.index].copy()
            if self.absolute_joint_targets:
                # Holding a fixed target requires current measured feedback.
                # A zero delta instead recenters the servo every tick and can
                # remove the restoring effort needed to arrest drift.
                measured = observation_columns(observation.features, self.binding)["joint_position"]
                row = row - measured[:7]
            self.index += 1
            return row[None]

        return source


class B1Runner:
    """Reset, shared inspection, fresh observations, policy chunks and safety stops.

    IO owns simulator execution and a stop-only safety monitor. The runner sees
    RGB-D/proprioception and robot FK, never door truth or evaluator progress.
    """

    def __init__(
        self,
        policy,
        observer,
        io,
        *,
        temporal_ensemble=False,
        n_action_steps=None,
        pilot_inference_only=False,
        admission_source=None,
        observed_opening=None,
        certify_policy_withdrawal=False,
    ):
        if observer.binding != policy.binding or io.binding != policy.binding:
            raise ValueError("Policy and observer perception bindings differ")
        assert_checkpoint_runtime_compatible(policy.robot_asset, io.robot_asset)
        self.policy, self.observer, self.io = policy, observer, io
        if pilot_inference_only and not isinstance(policy.binding, PilotBinding):
            raise ValueError("Inference-only pilot requires an explicit pilot binding")
        self.pilot_inference_only = pilot_inference_only
        self.admission_source = admission_source
        self.push_switch_time_s = None
        self.late_push_switches = ()
        self.push_posture = None
        self.push_tracking = None
        self.panel_alignment = None
        self.posture_updates = 0
        self.joint_approach = None
        self.joint_push = None
        self.joint_release = None
        self.observed_opening = observed_opening
        self.certify_policy_withdrawal = certify_policy_withdrawal
        self.source_options = dict(
            temporal_ensemble=temporal_ensemble, n_action_steps=n_action_steps
        )
        self.adapter = ActionAdapter(
            policy.action_space,
            observer.binding.config["max_gap_s"],
            profile=geometry_profile(observer.binding),
        )
        self.pending = deque()
        self.stopped = True

    def reset(self, seed=0):
        self.pending.clear()
        self.push_switch_time_s = None
        self.late_push_switches = ()
        self.posture_updates = 0
        if self.joint_approach is not None:
            self.joint_approach.reset()
        if self.joint_push is not None:
            self.joint_push.reset()
        self.adapter.reset()
        if self.observed_opening is not None:
            self.observed_opening.reset()
        if self.joint_release is not None:
            self.joint_release.reset()
        self.observer.reset()
        self.policy.reset(seed)
        self.source = self.policy.chunk_source(lambda obs: obs.features, **self.source_options)
        self.io.reset()
        self.stopped = False

    @property
    def late_push_switch(self):
        return self.late_push_switches[0] if self.late_push_switches else (None, None)

    def stop(self, reason, steps, *, complete=False):
        switch = getattr(self.policy, "contact_push", None)
        self.push_switch_time_s = None if switch is None else switch.switch_time_s
        # Resetting the temporal observer also resets the policy selector.
        self.late_push_switches = tuple(getattr(switch, "switches", ()))
        self.pending.clear()
        self.source = None
        self.io.stop()
        self.stopped = True
        self.adapter.reset()
        self.observer.reset()
        return RolloutResult(reason, steps, complete)

    def motion_safety_reason(self, stage):
        release = self.joint_release
        if self.certify_policy_withdrawal or (
            release is not None and release.started_s is not None and release.parked_s is None
        ):
            # The monitor can defer orientation only after acknowledged unloading.
            # Dispatch then checks the new request, bounded target and sweep.
            return self.io.safety_reason(stage, defer_unloading_orientation=True)
        return self.io.safety_reason(stage)

    def loaded_policy_command(self, now):
        if self.policy.contact_push is not None:
            return self.policy.contact_push.switch_time_s is not None
        # The diagnostic prefix uses the original A1 checkpoint after handoff.
        # Never modify reference rows or apply loaded feedback in free motion.
        prefix = self.policy.diagnostic_prefix
        if prefix is None or not prefix.handed_off:
            return False
        evidence = self.io.safety.checks.contact_monitor.result
        return (
            evidence is not None
            and evidence.status == "contact"
            and abs(evidence.time_s - now) <= 1e-8
        )

    def inspect(self, geometry_wait_s=0.0):
        """Use the common neck schedule and hold the parked tool through warmup."""
        startup = getattr(self.policy, "startup", None)
        if startup is not None:
            # Explicit temporal intermediate producer owns fresh, guarded startup.
            # Normal per-row readiness/admission checks run before any prediction.
            return startup(self.observer, self.io)
        cfg = self.observer.binding.config
        points = np.asarray(cfg["inspection"]["waypoints"])
        end = float(points[-1, 0]) + cfg["warmup_s"]
        count = int(np.ceil(end / self.io.dt - 1e-8))
        observation = self.observer.update(self.io.observe())
        for tick in range(count):
            if reason := self.io.safety_reason("inspect"):
                return observation, reason
            time_s = (tick + 1) * self.io.dt
            target = [np.interp(time_s, points[:, 0], points[:, j]) for j in (1, 2)]
            self.io.set_neck_target(target)
            self.io.hold_step()
            observation = self.observer.update(self.io.observe())
        if reason := self.io.safety_reason("inspect"):
            return observation, reason
        if geometry_wait_s:
            # Keep the arm parked and the sensors and stop checks running while
            # the final inspection image is processed. Use only published support.
            deadline = observation.time_s + geometry_wait_s
            while True:
                local = observation.estimate.local if observation.estimate is not None else None
                try:
                    if local is None:
                        raise ValueError("missing_local_geometry")
                    validate_local_contact(
                        local, observation.time_s, generation=observation.generation
                    )
                    break
                except ValueError as error:
                    if observation.time_s >= deadline - 1e-9:
                        return observation, f"inspection_geometry_timeout: {error}"
                self.io.hold_step()
                observation = self.observer.update(self.io.observe())
                if reason := self.io.safety_reason("inspect"):
                    return observation, reason
        if isinstance(self.policy.binding, PilotBinding):
            require_features(observation, self.policy.binding)
            return observation, ""
        return observation, "" if observation.valid else observation.reason

    def run(self, *, max_ticks=None, seed=0, prepare_observer=None, geometry_wait_s=0.0):
        default_budget = min(
            self.io.max_ticks, getattr(self.policy, "control_ticks", self.io.max_ticks)
        )
        budget = default_budget if max_ticks is None else max_ticks
        if not isinstance(budget, int) or not 1 <= budget <= self.io.max_ticks:
            raise ValueError("Rollout budget must stay within the shared episode horizon")
        if not np.isfinite(geometry_wait_s) or geometry_wait_s < 0:
            raise ValueError("Invalid inspection wait duration")
        steps = 0
        try:
            self.reset(seed)
            if prepare_observer is not None:
                prepare_observer()
            observation, reason = self.inspect(geometry_wait_s)
            if reason:
                return self.stop(reason, steps)
            for _ in range(budget):
                monitor_stage = "inspect" if self.pilot_inference_only else None
                if reason := self.motion_safety_reason(monitor_stage):
                    return self.stop(reason, steps)
                if isinstance(self.policy.binding, PilotBinding):
                    require_features(observation, self.policy.binding)
                elif not observation.valid:
                    return self.stop(observation.reason, steps)
                if validate := getattr(self.policy, "validate_observation", None):
                    validate(observation)
                row = None
                if (
                    self.joint_push is not None
                    and self.policy.contact_push.contact_since is not None
                ):
                    self.joint_push.observe_target(observation.time_s, self.io)
                prefix = getattr(self.policy, "diagnostic_prefix", None)
                takeover = getattr(self.policy, "contact_takeover", None)
                if (
                    self.joint_release is not None
                    and (prefix is None or prefix.handed_off)
                    and (takeover is None or takeover.active)
                ):
                    row = self.joint_release.action(
                        observation, self.observed_opening, self.io, self.policy.binding
                    )
                    if row is not None and takeover is not None:
                        self.policy.reference_command = False
                if (
                    row is None
                    and self.joint_approach is not None
                    and self.policy.contact_push.switch_time_s is None
                ):
                    if not self.policy.contact_push.select(observation.time_s):
                        row = self.joint_approach.action(observation, self.io, self.policy.binding)
                if row is None and self.joint_push is not None and not self.pending:
                    if self.policy.contact_push.select(observation.time_s):
                        row = self.joint_push.action(observation, self.io, self.policy.binding)
                if row is not None:
                    self.pending.clear()
                elif self.policy.action_space == A4_OBJ_CENTRIC_CHUNK:
                    if self.adapter.motion is None:
                        # Replan at each segment boundary, never average discrete stages.
                        row = self.source(observation)[0]
                else:
                    if not self.pending:
                        self.pending.extend(self.source(observation))
                    row = self.pending.popleft()
                learned_feedback = not getattr(self.policy, "reference_command", False) and (
                    self.joint_release is None or self.joint_release.started_s is None
                )
                if (
                    self.panel_alignment is not None
                    and learned_feedback
                    and (prefix is None or prefix.handed_off)
                ):
                    row = self.panel_alignment(observation, row)
                if (
                    self.push_posture is not None
                    and learned_feedback
                    and self.loaded_policy_command(observation.time_s)
                ):
                    adjusted = self.push_posture(
                        observation, row, self.policy.policy.n_action_steps
                    )
                    self.posture_updates += int(np.max(np.abs(adjusted - row)) > 1e-8)
                    row = adjusted
                    if self.push_tracking is not None:
                        row = self.push_tracking(
                            observation, row, self.policy.policy.n_action_steps
                        )
                if self.pilot_inference_only:
                    self.adapter.interpret(row, estimate=observation.estimate)
                    return self.stop("unqualified_pilot_inference_only", steps)
                tool = self.io.tool_pose()
                admission = None
                if self.adapter.profile == OPERATIONAL_V1 and self.adapter.motion is None:
                    if self.admission_source is None:
                        return self.stop("missing_action_admission_source", steps)
                    admission = self.admission_source(observation, tool, row, budget - steps)
                    if admission is not None and admission.admitted is False:
                        return self.stop(admission.reason or "action_not_admitted", steps)
                command = self.adapter.command(
                    observation,
                    tool,
                    action=row,
                    remaining_ticks=budget - steps,
                    admission=admission,
                )
                self.io.execute(command)
                steps += 1
                observation = self.observer.update(self.io.observe())
                if reason := self.motion_safety_reason(command.stage):
                    return self.stop(reason, steps)
                if isinstance(self.policy.binding, PilotBinding):
                    require_features(observation, self.policy.binding)
                elif not observation.valid:
                    return self.stop(observation.reason, steps)
                if self.observed_opening is not None:
                    contact = self.io.safety.checks.contact_monitor.result
                    dq = observation_columns(observation.features, self.policy.binding)[
                        "joint_velocity"
                    ]
                    release = self.joint_release
                    if self.observed_opening.update(
                        observation,
                        contact,
                        self.io.tool_pose(),
                        dq[:7],
                        release is not None and release.started_s is not None,
                    ):
                        return self.stop("observed_task_complete", steps)
                    if (
                        getattr(release, "diagnostic_turn_deg", None) is not None
                        and release.parked_s is not None
                        and observation.time_s - release.parked_s
                        >= self.observed_opening.setup.stabilization_min_s
                    ):
                        return self.stop("diagnostic_withdrawal_window_complete", steps)
                if isinstance(self.policy, MatchedReplay) and steps == self.policy.control_ticks:
                    return self.stop("replay_complete", steps)
                if self.adapter.done:
                    return self.stop("predicted_end", steps, complete=True)
            return self.stop("time_budget", steps)
        except (ValueError, RuntimeError, KeyError, IndexError, TypeError, StopIteration) as error:
            return self.stop(f"invalid_execution: {error}", steps)
        except BaseException:
            self.stop("interrupted_execution", steps)
            raise
