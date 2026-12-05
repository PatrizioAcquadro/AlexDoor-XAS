"""Opt-in temporal ACT bridge to the maintained B1 A1 runner.

Producer ingress supplies real synchronized events, including acknowledged
applied targets. Geometry/admission/controller/stop logic remains in B1Runner.
"""

import numpy as np

from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.perception.contracts import OPERATIONAL_V1, geometry_profile
from alexdoor_xas.policies.act.temporal import TemporalActPolicy
from alexdoor_xas.policies.temporal import IncrementalObservationBuilder


class DiagnosticA1Prefix:
    """Fixed observed-runtime staging only; never a learned policy input or completion.

    Six-row boundaries preserve ACT replanning. Every staging row still uses the
    current observer, temporal readiness, admission and actual controller. After
    the declared handoff, this source permanently yields to ACT for that run.
    """

    def __init__(self, times, actions, command_count, control_dt):
        times, actions = np.asarray(times, float), np.asarray(actions, float)
        if (
            times.ndim != 1
            or actions.shape != (len(times), 7)
            or not np.isfinite(times).all()
            or not np.isfinite(actions).all()
            or not isinstance(command_count, int)
            or not 0 < command_count < len(times)
            or command_count % 6
            or not np.isfinite(control_dt)
            or control_dt <= 0
            or not np.allclose(np.diff(times), control_dt, atol=1e-7, rtol=0)
        ):
            raise ValueError(
                "Diagnostic prefix requires complete finite A1 rows and six-row timing"
            )
        self.times = times[: command_count + 1].copy()
        self.actions = actions[:command_count].copy()
        self.command_count, self.dt = command_count, control_dt
        self.reset()

    def reset(self):
        self.index, self.handed_off = 0, False

    def chunk(self, now_s):
        if self.handed_off:
            return None
        if not np.isclose(now_s, self.times[self.index], atol=1e-7, rtol=0):
            raise ValueError("Diagnostic prefix differs from the actual observation clock")
        if self.index == self.command_count:
            self.handed_off = True
            return None
        begin = self.index
        self.index += 6
        return self.actions[begin : self.index].copy()


class ObservedApproachTakeover:
    """Hand a learned approach to the sensor teacher at a measured precontact gap."""

    def __init__(self, teacher, gap_m):
        if not np.isfinite(gap_m) or gap_m <= 0:
            raise ValueError("Approach takeover gap must be finite and positive")
        self.teacher, self.gap_m = teacher, gap_m
        self.reset()

    def reset(self):
        self.teacher.reset()
        self.active = self.started = False

    def observe(self, observation):
        if not self.active:
            self.teacher.observe_panel(observation)

    def chunk(self, observation):
        if not self.active:
            if not self.started:
                self.started = True
                return None
            evidence = self.teacher.contact.result
            if (
                evidence is None
                or evidence.status != "separated"
                or not abs(evidence.time_s - observation.time_s) < 1e-8
                or len(evidence.finger_separation_intervals_m) != 2
                or not all(
                    0 < lo <= hi <= self.gap_m for lo, hi in evidence.finger_separation_intervals_m
                )
            ):
                return None
            self.teacher.transition("approach", observation.time_s)
            self.active = True
        return self.teacher.propose(observation)


class ObservedContactTakeover:
    """Run ACT until sustained measured contact, then let the sensor teacher act."""

    def __init__(self, teacher, delay_s=0.0, *, turn_deg=None):
        if turn_deg is not None and not (0 < turn_deg < 180 and delay_s == 0):
            raise ValueError("Contact turn must be between 0 and 180 degrees and used alone")
        self.turn_rad = None if turn_deg is None else np.deg2rad(turn_deg)
        if not np.isfinite(delay_s) or delay_s < 0:
            raise ValueError("Contact takeover delay must be finite and nonnegative")
        self.teacher, self.delay_s = teacher, delay_s
        self.reset()

    def reset(self):
        self.teacher.reset()
        self.contact_since = None
        self.active = False

    def observe(self, observation):
        if self.active:
            return
        # Track the opening from the ordinary start throughout the learned prefix.
        self.teacher.observe_panel(observation)
        now = observation.time_s
        if not self.teacher.has_contact(now):
            self.contact_since = None
        elif self.contact_since is None:
            self.contact_since = now

    def chunk(self, observation):
        if (
            self.contact_since is None
            or observation.time_s - self.contact_since < self.delay_s - 1e-8
        ):
            return None
        if not self.active:
            # Start at the currently delivered wrist and contact point. The learner
            # may have moved both since contact was first established.
            patch, angle = self.teacher.observe_panel(observation)
            if self.turn_rad is not None and angle < self.turn_rad:
                return None
            self.teacher.begin_push(patch.world_pose, angle, observation.time_s)
            self.active = True
        return self.teacher.propose(observation)


class ContactPushPolicy:
    """Select learned pushing at the first replan after sustained sensor contact."""

    contact_duration_s = 0.30

    def __init__(self, policy, monitor):
        self.policy, self.monitor = policy, monitor
        self.contact_since = self.switch_time_s = None

    def reset(self, episode_id, generation):
        self.contact_since = self.switch_time_s = None
        if self.policy is not None:
            self.policy.reset(episode_id, generation)

    def observe(self, now):
        evidence = self.monitor.result
        if (
            evidence is None
            or evidence.status != "contact"
            or not abs(evidence.time_s - now) < 1e-8
        ):
            self.contact_since = None
        elif self.contact_since is None:
            self.contact_since = now

    def observe_observation(self, observation):
        self.observe(observation.time_s)

    def select(self, now):
        if self.switch_time_s is None and self.contact_since is not None:
            if now - self.contact_since >= self.contact_duration_s - 1e-8:
                self.switch_time_s = now
        return self.switch_time_s is not None


class ObservedTurnPush(ContactPushPolicy):
    """Choose the late ACT push at a replan after measured contact and panel rotation."""

    def __init__(self, early, late, monitor, turn_deg, *, additional_stages=()):
        stages = [(turn_deg, late), *additional_stages]
        turns = [turn for turn, _ in stages]
        if not all(0 < turn < 180 for turn in turns) or np.any(np.diff(turns) <= 0):
            raise ValueError("Expected increasing observed panel turns below 180 degrees")
        super().__init__(early, monitor)
        self.early, self.stages = early, stages
        self.switches = []
        self.anchor = self.identity = self.angle = None

    @property
    def late_switch_s(self):
        return self.switches[0][0] if self.switches else None

    @property
    def switch_angle(self):
        return self.switches[0][1] if self.switches else None

    def reset(self, episode_id, generation):
        self.policy = self.early
        super().reset(episode_id, generation)
        for _, policy in self.stages:
            policy.reset(episode_id, generation)
        self.switches.clear()
        self.anchor = self.identity = self.angle = None

    def observe_observation(self, observation):
        from alexdoor_xas.perception.contracts import validate_local_contact

        super().observe_observation(observation)
        self.angle = None
        if self.contact_since is None or len(self.switches) == len(self.stages):
            return
        patch = validate_local_contact(
            observation.estimate.local, observation.time_s, generation=observation.generation
        )
        identity = (observation.generation, patch.patch_id)
        normal = patch.world_pose.rot[:, 0]
        if self.anchor is None:
            self.anchor, self.identity = normal.copy(), identity
        if identity != self.identity:
            raise ValueError("Changed observed patch during learned pushing")
        self.angle = float(
            np.rad2deg(
                np.arctan2(np.linalg.norm(np.cross(self.anchor, normal)), self.anchor @ normal)
            )
        )

    def select(self, now):
        enabled = super().select(now)
        index = len(self.switches)
        if enabled and self.angle is not None and index < len(self.stages):
            threshold, policy = self.stages[index]
            if self.angle >= threshold:
                self.policy = policy
                self.switches.append((now, self.angle))
        return enabled


class TemporalA1Execution:
    def __init__(
        self,
        policy,
        binding,
        robot_asset,
        observations,
        *,
        reuse=False,
        startup=None,
        diagnostic_prefix=None,
        contact_takeover=None,
        contact_push=None,
    ):
        cfg = observations.config
        if (
            policy.config.model_contract() != cfg.model_contract()
            or cfg.history_s != 4
            or policy.chunk_size != 12
            or policy.n_action_steps != 6
            or geometry_profile(binding) != OPERATIONAL_V1
            or (
                startup is None
                and (
                    not np.isclose(
                        cfg.static_time_s, binding.config["inspection"]["waypoints"][-1][0]
                    )
                    or not np.isclose(cfg.warmup_s, binding.config["warmup_s"])
                )
            )
            or (startup is not None and (not callable(startup) or cfg.static_time_s != 0))
        ):
            raise ValueError(
                "Temporal execution requires the explicit 4s/12/6 A1 inspection recipe"
            )
        if diagnostic_prefix is not None and (
            not isinstance(diagnostic_prefix, DiagnosticA1Prefix)
            or startup is not None
            or not np.isclose(diagnostic_prefix.dt, cfg.control_dt_s, atol=1e-9, rtol=0)
        ):
            raise ValueError("Observed reference prefix requires the normal temporal startup")
        self.diagnostic_prefix = diagnostic_prefix
        if contact_takeover is not None and (startup is not None or diagnostic_prefix is not None):
            raise ValueError("Contact takeover requires an unassisted ordinary start")
        self.contact_takeover = contact_takeover
        if contact_push is not None and (
            startup is not None
            or diagnostic_prefix is not None
            or (
                contact_takeover is not None
                and not isinstance(contact_takeover, ObservedContactTakeover)
            )
            or (
                contact_push.policy is not None
                and (
                    contact_push.policy.config.model_contract() != cfg.model_contract()
                    or (contact_push.policy.chunk_size, contact_push.policy.n_action_steps)
                    != (12, 6)
                )
            )
        ):
            raise ValueError(
                "Learned contact switch requires compatible ordinary-start A1 policies"
            )
        self.contact_push = contact_push
        self.reference_command = False
        self.policy, self.binding, self.robot_asset = policy, binding, robot_asset
        self.observations, self.reuse = observations, bool(reuse)
        self.action_space, self.chunk_size = A1_JOINT_DELTA, 12
        self.startup = startup
        self.snapshot = None

    def reset(self, seed=0):
        self.reference_command = False
        if self.diagnostic_prefix is not None:
            self.diagnostic_prefix.reset()
        if self.contact_takeover is not None:
            self.contact_takeover.reset()
        self.snapshot = None
        self.policy.reset(self.observations.episode_id, self.observations.generation)
        if self.contact_push is not None:
            self.contact_push.reset(self.observations.episode_id, self.observations.generation)

    def validate_observation(self, observation):
        # Called on EVERY executed row, including rows pending from a chunk.
        # No prediction from an older query bypasses current sensory freshness.
        self.snapshot = None
        if observation.generation != self.observations.generation:
            raise ValueError("Temporal execution generation mismatch")
        snapshot = self.observations.readiness(observation.time_s)
        self.policy.validate_snapshot(snapshot, now_s=observation.time_s)
        self.snapshot = snapshot
        if self.contact_takeover is not None:
            self.contact_takeover.observe(observation)
        if self.contact_push is not None:
            self.contact_push.observe_observation(observation)

    def predict(self, snapshot, *, now_s, reuse):
        policy = self.policy
        if self.contact_push is not None and self.contact_push.select(now_s):
            policy = self.contact_push.policy
            if policy is None:
                raise ValueError("Joint push requires per-tick action dispatch")
        return policy.predict(snapshot, now_s=now_s, reuse=reuse)

    def chunk_source(self, observe, *, temporal_ensemble=False, n_action_steps=None):
        if temporal_ensemble or n_action_steps not in (None, 6):
            raise ValueError("Temporal ACT executes six ordered rows without ensembling")

        def source(observation):
            if self.snapshot is None or self.snapshot["decision_time_s"] != observation.time_s:
                raise ValueError("Validate current temporal observations before replanning")
            if self.contact_takeover is not None and (
                self.contact_push is None
                or (
                    self.contact_push.switch_time_s is not None
                    and observation.time_s > self.contact_push.switch_time_s
                )
            ):
                correction = self.contact_takeover.chunk(observation)
                if correction is not None:
                    self.reference_command = True
                    return correction
            if self.diagnostic_prefix is not None:
                prefix = self.diagnostic_prefix.chunk(observation.time_s)
                if prefix is not None:
                    self.reference_command = True
                    return prefix
            self.reference_command = False
            snapshot = self.observations.build(observation.time_s)
            chunk = np.asarray(self.predict(snapshot, now_s=observation.time_s, reuse=self.reuse))
            if chunk.shape != (12, 7) or not np.isfinite(chunk).all():
                raise ValueError("Invalid temporal A1 action chunk")
            return chunk[:6].copy()

        return source


class TemporalIngressObserver:
    """Keep the existing geometry observer; add explicit native producer events.

    `events(sensor, observation)` drains newly available event dictionaries for
    IncrementalObservationBuilder.append. It must never manufacture applications
    from requested actions. Images use the shared preprocess_rgbd function.
    """

    def __init__(self, observer, execution, events):
        self.observer, self.execution, self.events = observer, execution, events

    def __getattr__(self, name):
        return getattr(self.observer, name)

    def reset(self):
        self.observer.reset()
        # B1Observer emits the provider's generation when one is present. The
        # provider may have been reset before the observer was constructed.
        provider = getattr(self.observer, "provider", None)
        generation = getattr(provider, "generation", self.observer.generation)
        self.execution.observations.reset(generation)
        self.execution.reset()

    def update(self, sensor):
        observation = self.observer.update(sensor)
        for event in self.events(sensor, observation):
            self.execution.observations.append(**event)
        return observation


def temporal_a1_runner(
    checkpoint,
    observer,
    io,
    *,
    config,
    episode_id,
    events,
    feedback_contract=None,
    reuse=False,
    device="cuda:0",
    admission_source=None,
    startup=None,
    diagnostic_prefix=None,
    contact_takeover=None,
    push_checkpoint=None,
    joint_push_checkpoint=None,
    late_push_checkpoint=None,
    late_push_turn_deg=None,
    additional_push_stages=(),
):
    """Load a compatible checkpoint and explicitly opt into temporal A1 execution.

    Caller owns the native event source and its reset, actual application acks,
    and synchronized clocks. For a reconstructed intermediate state, pass
    config.static_time_s=0 and startup(observer, io) -> (observation, reason).
    This explicit producer callback must reconstruct/qualify the loaded state,
    acquire a fresh reference and perform guarded pre-roll after IO reset. A
    nonempty reason stops through normal IO. No closed-door neck/park sequence
    is run for this mode; current readiness and per-row admission still apply.
    An explicit diagnostic_prefix stages a normal-start phase through the same
    live checks and event ingress, then permanently hands control to ACT. It
    cannot be combined with reconstructed startup. The caller must label every
    staging command and exclude the entire mixed run from learned completion.
    This entry point never launches a simulator.
    """
    from alexdoor_xas.policies.rollout import B1Runner

    if not np.isclose(io.dt, config.control_dt_s, atol=1e-9, rtol=0):
        raise ValueError("Temporal checkpoint/control interval mismatch")
    policy = TemporalActPolicy.from_checkpoint(
        checkpoint, config=config, runtime_asset=io.robot_asset, device=device
    )
    contact_push = None
    if (
        (late_push_checkpoint is None) != (late_push_turn_deg is None)
        or (late_push_checkpoint is not None and push_checkpoint is None)
        or (additional_push_stages and late_push_checkpoint is None)
    ):
        raise ValueError("Late push requires an initial push checkpoint and observed turn")
    if joint_push_checkpoint is not None:
        if push_checkpoint is not None or contact_takeover is not None:
            raise ValueError("Select a single learned contact controller")
        contact_push = ContactPushPolicy(None, io.safety.checks.contact_monitor)
    if push_checkpoint is not None:
        push_policy = TemporalActPolicy.from_checkpoint(
            push_checkpoint, config=config, runtime_asset=io.robot_asset, device=device
        )
        monitor = io.safety.checks.contact_monitor
        if late_push_checkpoint is None:
            contact_push = ContactPushPolicy(push_policy, monitor)
        else:
            stages = []
            for turn, path in [(late_push_turn_deg, late_push_checkpoint), *additional_push_stages]:
                late = TemporalActPolicy.from_checkpoint(
                    path, config=config, runtime_asset=io.robot_asset, device=device
                )
                stages.append((turn, late))
            contact_push = ObservedTurnPush(
                push_policy, stages[0][1], monitor, stages[0][0], additional_stages=stages[1:]
            )
    observations = IncrementalObservationBuilder(
        config, episode_id=episode_id, feedback_contract=feedback_contract
    )
    execution = TemporalA1Execution(
        policy,
        observer.binding,
        io.robot_asset,
        observations,
        reuse=reuse,
        startup=startup,
        diagnostic_prefix=diagnostic_prefix,
        contact_takeover=contact_takeover,
        contact_push=contact_push,
    )
    runner = B1Runner(
        execution,
        TemporalIngressObserver(observer, execution, events),
        io,
        n_action_steps=6,
        admission_source=admission_source,
    )
    if joint_push_checkpoint is not None:
        from alexdoor_xas.policies.joint_push import JointPush

        runner.joint_push = JointPush(joint_push_checkpoint)
    return runner
