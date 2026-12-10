"""Saved measured-event replay through B1Runner; no physics or learned success."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.perception.admission import ActionAdmission, admit_action
from alexdoor_xas.perception.contracts import (
    OPERATIONAL_V1,
    LocalContactSelection,
    LocalMaterialState,
)
from alexdoor_xas.policies.act.execution import (
    ContactPushPolicy,
    ObservedTurnPush,
    TemporalA1Execution,
    TemporalIngressObserver,
)
from alexdoor_xas.policies.act.temporal import TemporalActPolicy
from alexdoor_xas.policies.common.b1_contract import PILOT_SCHEMA, PilotBinding
from alexdoor_xas.policies.observations import B1Observer, FeatureBlock, VisualEncoding
from alexdoor_xas.policies.rollout import B1Runner
from alexdoor_xas.policies.temporal import IncrementalObservationBuilder, TemporalConfig
from helpers import TEST_ROBOT_REF, NumericalIO, operational_provider
from perception_helpers import action_inputs, operational_estimate, supported_patch


class PredictionFixture:
    """Deterministic ordered output fixture; never represents learned behavior."""

    chunk_size, n_action_steps = 12, 6
    validate_snapshot = TemporalActPolicy.validate_snapshot

    def __init__(self, config):
        self.config, self.calls = config, []

    def reset(self, episode_id, generation):
        self.episode_id, self.generation = episode_id, generation
        self.calls.clear()

    def predict(self, snapshot, **kwargs):
        self.validate_snapshot(snapshot, now_s=kwargs["now_s"])
        start = len(self.calls) * 100
        self.calls.append(snapshot["decision_time_s"])
        return (start + np.arange(84).reshape(12, 7)) / 100000


@pytest.fixture
def replay_runner(tmp_path, b1_binding):
    release = b1_binding.to_dict()
    release["config"].update(geometry_profile=OPERATIONAL_V1, warmup_s=0.2)
    release["config"]["inspection"]["waypoints"] = [[0, 0, 0], [0.5, 0, 0]]
    release["config"]["inspection"]["sample_times_s"] = [0.5]
    release.update(schema=PILOT_SCHEMA, offline_passed=False, dynamic_passed=False, frozen=False)
    release["config"]["encoder"] = "numerical-fixture"
    binding = PilotBinding.from_dict(release)
    cfg = TemporalConfig(image_size=(2, 3), static_time_s=0.5)
    # Persist the sensory events separately from commands/geometry. On every
    # reset they are re-read as a new generation, never carried across resets.
    path = tmp_path / "measured-events.npz"
    np.savez(
        path,
        times=np.arange(121) / 60,
        q=np.zeros((121, 9)),
        dq=np.zeros((121, 9)),
        images=np.zeros((21, 5, 2, 3), "f4"),
    )
    saved = np.load(path)

    class Observer:
        generation = -1

        def reset(self):
            self.generation += 1

        def update(self, sensor):
            t = sensor["time_s"]
            return SimpleNamespace(
                time_s=t,
                frame=sensor["frame"],
                generation=self.generation,
                valid=True,
                features_available=True,
                reason="numerical_fixture",
                geometry_profile=OPERATIONAL_V1,
                features=np.zeros(binding.obs_dim),
                feature_support=VisualEncoding(
                    FeatureBlock(
                        np.zeros(2), min(t, 0.5), min(t, 0.5), sensor["frame"], self.generation
                    ),
                    FeatureBlock(np.zeros(2), t, t, sensor["frame"], self.generation),
                ),
                estimate=operational_estimate(t, self.generation),
            )

    class IO(NumericalIO):
        dt, max_ticks = 1 / 60, 120

        def reset(self):
            super().reset()
            self.pose = operational_estimate().operational.contact.world_pose
            self.q, self.applied = np.zeros(7), []

        def observe(self):
            sensor = super().observe()
            sensor["time_s"] = float(saved["times"][self.clock])
            return sensor

        def execute(self, command):
            # The existing numerical controller, with each row's measured q.
            import torch

            from alexdoor_xas.kinematics.pose_control import bounded_joint_step

            self.q += 0.001  # distinguish measured q from previous target/chunk anchor
            target, _ = bounded_joint_step(
                torch.tensor(command.value[None]),
                torch.tensor(self.q[None]),
                torch.tensor(np.tile([-2, 2], (7, 1))[None]),
                torch.ones(1, 7),
                self.dt,
            )
            self.applied.append((self.q.copy(), target.numpy()[0]))
            super().execute(command)

    observer = Observer()
    observer.binding = binding
    io = IO(binding)
    observations = IncrementalObservationBuilder(cfg, episode_id="saved-events")
    policy = PredictionFixture(cfg)
    execution = TemporalA1Execution(policy, binding, TEST_ROBOT_REF, observations)
    drop_after = [None]

    def events(sensor, observation):
        i, gen = sensor["frame"], observation.generation
        t = float(saved["times"][i])
        if drop_after[0] is not None and i > drop_after[0]:
            return []
        result = [
            dict(field=key, acquired=t, available=t, generation=gen, values=saved[key][i])
            for key in ("q", "dq")
        ]
        if i % 6 == 0:
            result.append(
                dict(
                    field="images",
                    acquired=t,
                    available=t,
                    generation=gen,
                    values=saved["images"][i // 6],
                    source_index=i,
                )
            )
        return result

    admissions = []

    def admission(observation, tool, row, remaining):
        proposal, evidence, limits = action_inputs(observation.estimate)
        proposal = replace(
            proposal,
            source="policy",
            action_space=A1_JOINT_DELTA,
            action=row,
            loaded=False,
            times_s=np.array([observation.time_s, observation.time_s + io.dt]),
        )
        evidence = tuple(replace(e, unloaded_separation_m=0.1) for e in evidence)
        result = admit_action(
            observation.estimate,
            proposal,
            evidence,
            limits,
            observation.time_s,
            generation=observation.generation,
        )
        assert result.admitted, result.reason
        admissions.append(row.copy())
        return result

    runner = B1Runner(
        execution,
        TemporalIngressObserver(observer, execution, events),
        io,
        admission_source=admission,
    )
    return runner, io, policy, execution, admissions, drop_after


def test_saved_events_order_six_of_twelve_replan_current_q_and_reset(replay_runner):
    runner, io, policy, execution, admissions, _ = replay_runner
    result = runner.run(max_ticks=13)
    assert result.reason == "time_budget" and result.control_steps == 13
    assert not result.predicted_complete
    expected = np.concatenate(
        [(100 * i + np.arange(84).reshape(12, 7))[:6] / 100000 for i in range(3)]
    )[:13]
    np.testing.assert_array_equal([c.value for c in io.commands], expected)
    np.testing.assert_array_equal(admissions, expected)
    for row, (q, applied) in zip(expected, io.applied, strict=True):
        np.testing.assert_allclose(applied, q + row, atol=1e-9)
    # Stop clears ingress/prediction state; a new run replays a new generation.
    assert not runner.pending and runner.source is None and execution.snapshot is None
    assert not any(execution.observations.rows.values())
    assert runner.run(max_ticks=7).control_steps == 7
    np.testing.assert_array_equal([c.value for c in io.commands], expected[:7])


def test_learned_push_switch_requires_fresh_continuous_contact_and_resets(replay_runner):
    runner, _, approach, execution, _, _ = replay_runner
    push = PredictionFixture(approach.config)
    monitor = SimpleNamespace(result=None)
    selector = ContactPushPolicy(push, monitor)
    execution.contact_push = selector
    execution.reset()
    sent = []
    for name, model in (("approach", approach), ("push", push)):
        model.predict = lambda snapshot, *, now_s, reuse, label=name: sent.append(label)
    for tick in range(43):
        now = tick / 60
        monitor.result = SimpleNamespace(
            status="separated" if tick == 40 else "contact",
            time_s=now if tick != 12 else now - 0.1,
        )
        selector.observe(now)
        if tick % 6 == 0:
            execution.predict({}, now_s=now, reuse=False)
    assert sent == ["approach"] * 6 + ["push"] * 2
    assert selector.switch_time_s == 36 / 60
    assert not execution.reference_command
    runner.stop("observed_stop", 42)
    assert runner.push_switch_time_s == 36 / 60
    assert selector.switch_time_s is None and not selector.select(1)


def test_late_push_needs_fresh_contact_and_the_same_material(replay_runner):
    runner, _, approach, execution, _, _ = replay_runner
    early, late = PredictionFixture(approach.config), PredictionFixture(approach.config)
    monitor = SimpleNamespace(result=None)
    last = PredictionFixture(approach.config)
    with pytest.raises(ValueError, match="increasing"):
        ObservedTurnPush(early, late, monitor, 20, additional_stages=[(20, last)])
    selector = ObservedTurnPush(early, late, monitor, 20, additional_stages=[(34, last)])
    execution.contact_push = selector
    selector.reset("door", 0)

    def observe(t, angle, *, age=0, identity="panel"):
        patch = supported_patch(identity, t)
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        patch = replace(patch, world_pose=replace(patch.world_pose, rot=rotation))
        local = LocalMaterialState(
            0, identity, (patch,), LocalContactSelection("p", identity, t, "policy")
        )
        monitor.result = SimpleNamespace(status="contact", time_s=t - age)
        selector.observe_observation(
            SimpleNamespace(time_s=t, generation=0, estimate=SimpleNamespace(local=local))
        )

    observe(1, 0)
    observe(1.4, 19)
    assert selector.select(1.4) and selector.policy is early
    observe(1.5, 23, age=0.1)
    assert selector.select(1.5) and selector.policy is early
    with pytest.raises(ValueError, match="Changed observed patch"):
        observe(1.6, 24, identity="other")
    observe(1.7, 23)
    assert selector.select(1.7) and selector.policy is late
    assert selector.switches[0] == pytest.approx((1.7, 23))
    observe(1.8, 35, age=0.1)
    assert selector.select(1.8) and selector.policy is late
    observe(2.2, 35)
    assert selector.select(2.2) and selector.policy is last
    runner.stop("observed_stop", 42)
    np.testing.assert_allclose(runner.late_push_switches, [(1.7, 23), (2.2, 35)])
    assert selector.policy is early and not selector.switches
    runner.reset()
    assert runner.late_push_switches == ()


def test_stale_current_state_stops_pending_chunk_before_replan(replay_runner):
    runner, io, _, _, _, drop_after = replay_runner
    drop_after[0] = 42  # inspection ends here, then lose current state
    result = runner.run(max_ticks=13)
    assert result.reason.startswith("invalid_execution:")
    assert "stale" in result.reason
    assert result.control_steps == 3 < 6 and len(io.commands) == 3
    assert not runner.pending and io.stops == 1


def test_admission_refusal_and_physical_stop_preserve_existing_stop_path(replay_runner):
    runner, io, _, _, _, _ = replay_runner
    original_admission = runner.admission_source
    runner.admission_source = lambda *args: ActionAdmission(False, False, "fixed_safety_refusal")
    assert runner.run(max_ticks=8).reason == "fixed_safety_refusal"
    assert not io.commands and not runner.pending
    io.fail_after = 2
    runner.admission_source = original_admission
    result = runner.run(max_ticks=8)
    assert result.reason == "force_limit" and result.control_steps == 2
    assert not runner.pending and io.stops == 1


def test_execution_rejects_changed_horizon_and_ensembling(replay_runner):
    _, _, _, execution, _, _ = replay_runner
    for options in (dict(n_action_steps=12), dict(temporal_ensemble=True)):
        with pytest.raises(ValueError, match="six"):
            execution.chunk_source(None, **options)


def test_preinitialized_provider_generation_drives_temporal_reset(replay_runner):
    runner, io, policy, execution, _, _ = replay_runner
    provider = operational_provider(execution.binding)
    # SessionProvider initializes/resets itself before B1Observer is created.
    # Its generation is independent of the observer's local reset counter.
    provider.reset()
    observer = B1Observer(provider, provider.binding)
    assert provider.generation != observer.generation
    execution.binding = io.binding = provider.binding
    runner.observer = TemporalIngressObserver(observer, execution, runner.observer.events)
    for ticks in (13, 7):
        result = runner.run(max_ticks=ticks)
        assert result.reason == "time_budget" and result.control_steps == ticks
        assert len(io.commands) == ticks and not result.predicted_complete
        assert policy.generation == execution.observations.generation == provider.generation
        assert provider.generation != observer.generation
        assert not runner.pending and not any(execution.observations.rows.values())


def test_intermediate_startup_skips_closed_door_inspection_and_clears_context(replay_runner):
    runner, io, policy, execution, _, _ = replay_runner
    cfg = replace(execution.observations.config, static_time_s=0)
    execution.observations = IncrementalObservationBuilder(cfg, episode_id="fresh-intermediate")
    with pytest.raises(ValueError, match="inspection recipe"):
        TemporalA1Execution(policy, execution.binding, TEST_ROBOT_REF, execution.observations)
    calls = []

    def startup(observer, io):
        calls.append(observer.generation)
        observation = observer.update(io.observe())
        for _ in range(12):  # new measured pre-roll, using numerical IO only
            if reason := io.safety_reason(None):
                return observation, reason
            io.hold_step()
            observation = observer.update(io.observe())
        return observation, ""

    execution.startup = startup
    # Constructor validates explicit local-t=0 producer rather than closed inspection.
    TemporalA1Execution(
        policy, execution.binding, TEST_ROBOT_REF, execution.observations, startup=startup
    )
    for _ in range(2):
        result = runner.run(max_ticks=7)
        assert result.reason == "time_budget" and result.control_steps == 7
        assert io.clock == 19  # .2 s fresh pre-roll + seven rows; no closed inspection
        assert not any(execution.observations.rows.values())
    assert len(set(calls)) == 2
    execution.startup = lambda observer, io: (observer.update(io.observe()), "unqualified_reset")
    result = runner.run(max_ticks=7)
    assert result.reason == "unqualified_reset" and not io.commands


def test_observed_completion_ends_only_after_a_real_safe_policy_step(replay_runner):
    runner, io, *_ = replay_runner
    seen = []
    io.safety = SimpleNamespace(
        checks=SimpleNamespace(contact_monitor=SimpleNamespace(result=None))
    )
    runner.observed_opening = SimpleNamespace(
        reset=lambda: None, update=lambda *observations: seen.append(len(io.commands)) or True
    )
    result = runner.run(max_ticks=13)
    assert result.reason == "observed_task_complete" and result.control_steps == 1
    assert not result.predicted_complete
    assert seen == [1] and len(io.commands) == 1 and runner.stopped


def test_evaluator_counterfactual_replays_identical_a1_dispatch_and_observed_stop(replay_runner):
    runner, io, *_ = replay_runner
    observe = io.observe
    io.safety = SimpleNamespace(
        checks=SimpleNamespace(contact_monitor=SimpleNamespace(result=None))
    )
    runner.observed_opening = SimpleNamespace(
        reset=lambda: None, update=lambda observation, *_: observation.time_s >= 0.85
    )
    receipts = []
    for truth in (
        None,
        {"opening_angle_rad": 0, "task_success": False},
        {"opening_angle_rad": 1.5, "task_success": True},
    ):
        # Include the counterfactual at the sensor adapter boundary. Both temporal
        # ingress and the operational completion path must ignore evaluator fields.
        io.observe = observe if truth is None else lambda truth=truth: {**observe(), **truth}
        result = runner.run(max_ticks=20)
        assert result.reason == "observed_task_complete" and result.control_steps > 6
        receipts.append(
            (result, np.stack([cmd.value for cmd in io.commands]), np.asarray(io.applied))
        )
    for result, requested, applied in receipts[1:]:
        assert result == receipts[0][0]
        np.testing.assert_array_equal(requested, receipts[0][1])
        np.testing.assert_array_equal(applied, receipts[0][2])


def test_physical_safety_failure_has_priority_over_observed_completion(replay_runner):
    runner, io, *_ = replay_runner
    seen = []
    runner.observed_opening = SimpleNamespace(
        reset=lambda: None, update=lambda *args: seen.append(True)
    )
    io.safety_reason = lambda stage: "forced_safety" if io.commands else ""
    result = runner.run(max_ticks=13)
    assert result.reason == "forced_safety" and result.control_steps == 1
    assert seen == [] and not result.predicted_complete and runner.stopped


def test_learned_withdrawal_uses_dispatch_check_until_parking(replay_runner):
    runner, io, *_ = replay_runner
    release = SimpleNamespace(started_s=None, parked_s=None, reset=lambda: None)

    def action(observation, *_):
        if len(io.commands) == 1:
            release.started_s = observation.time_s
        if len(io.commands) == 3:
            release.parked_s = observation.time_s
        return None if release.started_s is None else np.zeros(7)

    release.action = action
    runner.joint_release = release
    seen = []

    def check(stage, *, defer_unloading_orientation=False):
        if stage != "inspect":
            seen.append((len(io.commands), defer_unloading_orientation))
            if len(io.commands) >= 2 and not defer_unloading_orientation:
                return "observed_contact_orientation"
        return ""

    io.safety_reason = check
    result = runner.run(max_ticks=8)
    assert result.reason == "observed_contact_orientation" and result.control_steps == 4
    assert seen == [
        (0, False),
        (1, False),
        (1, False),
        (2, True),
        (2, True),
        (3, True),
        (3, True),
        (4, False),
    ]


def test_single_policy_withdrawal_reaches_dispatch_with_the_orientation_check_pending(
    replay_runner,
):
    runner, io, *_ = replay_runner
    runner.certify_policy_withdrawal = True
    assert runner.joint_release is None
    execute = io.execute
    checked = []

    def check(stage, *, defer_unloading_orientation=False):
        if stage != "inspect" and len(io.commands) == 2:
            checked.append(defer_unloading_orientation)
            if not defer_unloading_orientation:
                return "observed_contact_orientation"
        return ""

    def dispatch(command):
        if len(io.commands) == 2:
            raise ValueError("uncertified_next_withdrawal")
        execute(command)

    io.safety_reason = check
    io.execute = dispatch
    result = runner.run(max_ticks=4)
    assert result.reason == "invalid_execution: uncertified_next_withdrawal"
    assert result.control_steps == 2 and checked == [True, True]


def test_diagnostic_prefix_hands_off_once_with_live_ingress_and_never_calls_act_early(
    replay_runner,
):
    from alexdoor_xas.policies.act.execution import DiagnosticA1Prefix

    runner, io, policy, execution, _, _ = replay_runner
    actions = np.arange(30 * 7).reshape(30, 7) / 1000000
    execution.diagnostic_prefix = DiagnosticA1Prefix(0.7 + np.arange(30) / 60, actions, 6, io.dt)
    execute, sources, queries = io.execute, [], []
    predict = policy.predict

    def record_predict(snapshot, **options):
        queries.append(snapshot["decision_time_s"])
        return predict(snapshot, **options)

    policy.predict = record_predict

    def record(command):
        sources.append(execution.reference_command)
        execute(command)

    io.execute = record
    aligned, withdrawal_checks = [], []

    def align(observation, row):
        aligned.append(observation.time_s)
        return row

    runner.panel_alignment = align
    runner.joint_release = SimpleNamespace(
        started_s=None,
        reset=lambda: None,
        action=lambda observation, *_: withdrawal_checks.append(observation.time_s),
    )
    result = runner.run(max_ticks=13)
    assert result.reason == "time_budget" and result.control_steps == 13
    assert sources == [True] * 6 + [False] * 7
    np.testing.assert_array_equal([c.value for c in io.commands[:6]], actions[:6])
    np.testing.assert_allclose(queries, [0.8, 0.9], atol=1e-9)
    np.testing.assert_allclose(aligned, 0.8 + np.arange(7) * io.dt)
    np.testing.assert_allclose(withdrawal_checks, 0.8 + np.arange(1, 7) * io.dt)
    assert not any(execution.observations.rows.values())
    sources.clear()
    queries.clear()
    assert runner.run(max_ticks=7).control_steps == 7
    assert sources == [True] * 6 + [False]
    np.testing.assert_allclose(queries, [0.8], atol=1e-9)


def test_prefix_posture_requires_handoff_and_current_loaded_observation(replay_runner):
    runner, io, _, execution, _, _ = replay_runner
    execution.diagnostic_prefix = SimpleNamespace(handed_off=False)
    monitor = SimpleNamespace(result=SimpleNamespace(time_s=2.0, status="contact"))
    io.safety = SimpleNamespace(checks=SimpleNamespace(contact_monitor=monitor))
    assert not runner.loaded_policy_command(2.0)
    execution.diagnostic_prefix.handed_off = True
    assert runner.loaded_policy_command(2.0)
    assert not runner.loaded_policy_command(2.1)
    monitor.result.status = "free"
    assert not runner.loaded_policy_command(2.0)


def test_diagnostic_prefix_stale_live_input_stops_before_act_and_keeps_safety(replay_runner):
    from alexdoor_xas.policies.act.execution import DiagnosticA1Prefix

    runner, io, policy, execution, _, drop_after = replay_runner
    execution.diagnostic_prefix = DiagnosticA1Prefix(
        0.7 + np.arange(30) / 60, np.zeros((30, 7)), 6, io.dt
    )
    drop_after[0] = 42
    result = runner.run(max_ticks=13)
    assert result.reason.startswith("invalid_execution:") and "stale" in result.reason
    assert result.control_steps == 3 and not policy.calls and io.stops == 1


def test_teacher_takeover_waits_for_continuous_load_and_labels_only_corrective_rows(replay_runner):
    from alexdoor_xas.policies.act.execution import ObservedContactTakeover

    runner, io, _, execution, _, _ = replay_runner
    corrections, anchors, sources = [], [], []
    teacher = SimpleNamespace(
        reset=lambda: None,
        observe_panel=lambda obs: (SimpleNamespace(world_pose=obs.time_s), obs.time_s / 2),
        has_contact=lambda t: round(t * 60) not in (42, 45),
        begin_push=lambda panel, angle, now: anchors.append(
            (round(panel * 60), round(angle * 120), round(now * 60))
        ),
        propose=lambda obs: corrections.append(round(obs.time_s * 60)) or np.zeros((1, 7)),
    )
    execution.contact_takeover = ObservedContactTakeover(teacher, delay_s=4 / 60)
    original = io.execute

    def record(command):
        sources.append(execution.reference_command)
        original(command)

    io.execute = record
    for _ in range(2):
        sources.clear()
        anchors.clear()
        corrections.clear()
        assert runner.run(max_ticks=15).control_steps == 15
        assert anchors == [(54, 54, 54)]
        assert sources == [False] * 12 + [True] * 3
        assert corrections == [54, 55, 56]


@pytest.mark.parametrize("joint_approach,delay", [(False, 0.4), (True, 0.4), (True, 0.1)])
def test_teacher_labels_begin_after_both_learned_policies_execute(
    replay_runner, joint_approach, delay
):
    from alexdoor_xas.policies.act.execution import ObservedContactTakeover

    runner, io, approach, previous, _, _ = replay_runner
    monitor = SimpleNamespace(result=None)

    def observe_panel(obs):
        monitor.result = SimpleNamespace(status="contact", time_s=obs.time_s)
        return SimpleNamespace(world_pose=None), 0.0

    teacher = SimpleNamespace(
        reset=lambda: None,
        observe_panel=observe_panel,
        has_contact=lambda now: monitor.result.time_s == now,
        begin_push=lambda *args: None,
        propose=lambda obs: np.zeros((1, 7)),
    )
    push = PredictionFixture(approach.config)
    execution = TemporalA1Execution(
        approach,
        previous.binding,
        previous.robot_asset,
        previous.observations,
        contact_push=ContactPushPolicy(push, monitor),
        contact_takeover=ObservedContactTakeover(teacher, delay),
    )
    runner.policy = runner.observer.execution = execution
    if joint_approach:
        runner.joint_approach = SimpleNamespace(reset=lambda: None, action=lambda *_: np.zeros(7))
    apply = io.execute
    actors = []
    aligned, paced = [], []
    runner.panel_alignment = lambda obs, row: aligned.append(len(actors)) or row
    runner.push_posture = lambda obs, row, ticks: paced.append(len(actors)) or row

    def record(command):
        actors.append(
            "teacher" if execution.reference_command else "push" if push.calls else "approach"
        )
        apply(command)

    io.execute = record
    for _ in range(2):
        actors.clear()
        aligned.clear()
        paced.clear()
        assert runner.run(max_ticks=26).control_steps == 26
        assert actors == ["approach"] * 18 + ["push"] * 6 + ["teacher"] * 2
        assert aligned == list(range(24))
        assert paced == list(range(18, 24))
        if joint_approach:
            assert not approach.calls


def test_observed_turn_hands_over_only_under_load_then_labels_learned_release(replay_runner):
    from alexdoor_xas.policies.act.execution import ObservedContactTakeover

    runner, io, _, execution, _, _ = replay_runner
    steps, anchors = [], []
    teacher = SimpleNamespace(
        reset=lambda: None,
        observe_panel=lambda obs: (
            SimpleNamespace(world_pose=None),
            np.deg2rad(round(obs.time_s * 60) - 42),
        ),
        has_contact=lambda now: round(now * 60) != 48,
        begin_push=lambda patch, angle, now: anchors.append(round(now * 60)),
        propose=lambda obs: np.zeros((1, 7)),
    )
    execution.contact_takeover = ObservedContactTakeover(teacher, turn_deg=5)

    def release(obs, *_):
        if round(obs.time_s * 60) >= 56:
            runner.joint_release.started_s = obs.time_s
            return np.zeros(7)
        return None

    runner.joint_release = SimpleNamespace(
        reset=lambda: None, started_s=None, parked_s=0, action=release
    )
    apply = io.execute

    def record(command):
        steps.append(execution.reference_command)
        apply(command)

    io.execute = record
    assert runner.run(max_ticks=18).control_steps == 18
    assert anchors == [54]
    assert steps == [False] * 12 + [True] * 2 + [False] * 4


def test_approach_takeover_requires_two_current_separated_fingers_and_stays_with_teacher():
    from alexdoor_xas.policies.act.execution import ObservedApproachTakeover

    changes = []
    evidence = SimpleNamespace(time_s=1.0, status="separated", finger_separation_intervals_m=())
    teacher = SimpleNamespace(
        reset=lambda: None,
        contact=SimpleNamespace(result=evidence),
        transition=lambda phase, now: changes.append((phase, now)),
        propose=lambda obs: "teacher",
    )
    takeover = ObservedApproachTakeover(teacher, 0.06)
    obs = SimpleNamespace(time_s=1.0)
    good = ((0.021, 0.050), (0.023, 0.060))
    evidence.finger_separation_intervals_m = good
    assert takeover.chunk(obs) is None  # An actual ACT prefix is required.
    for intervals in (good[:1], (good[0], (0.02, 0.061)), (good[0], (-0.001, 0.045))):
        evidence.finger_separation_intervals_m = intervals
        assert takeover.chunk(obs) is None
    evidence.finger_separation_intervals_m = good
    obs.time_s = 1.1
    assert takeover.chunk(obs) is None
    evidence.time_s, evidence.status = 1.1, "contact"
    assert takeover.chunk(obs) is None
    evidence.status = "separated"
    assert takeover.chunk(obs) == "teacher"
    evidence.status = "contact"
    assert takeover.chunk(obs) == "teacher"
    assert changes == [("approach", 1.1)]


def test_diagnostic_prefix_rejects_bad_clock_and_discards_future_teacher_commands():
    from alexdoor_xas.policies.act.execution import DiagnosticA1Prefix

    times, actions = 25.2 + np.arange(30) / 60, np.ones((30, 7))
    for count in (0, 5, 30):
        with pytest.raises(ValueError, match="six-row"):
            DiagnosticA1Prefix(times, actions, count, 1 / 60)
    prefix = DiagnosticA1Prefix(times, actions, 6, 1 / 60)
    assert prefix.actions.shape == (6, 7) and len(prefix.times) == 7
    with pytest.raises(ValueError, match="clock"):
        prefix.chunk(25.21)
    np.testing.assert_array_equal(prefix.chunk(25.2), actions[:6])
    with pytest.raises(ValueError, match="clock"):
        prefix.chunk(25.31)
    assert prefix.chunk(25.3) is None
    assert prefix.chunk(100.0) is None and prefix.handed_off


@pytest.mark.parametrize(
    "publication_tick,stop_tick,expected_ticks,reason",
    [(2, None, 2, ""), (5, None, 3, "inspection_geometry_timeout"), (2, 1, 1, "physical_stop")],
)
def test_parked_inspection_wait_uses_published_geometry_and_preserves_stops(
    publication_tick, stop_tick, expected_ticks, reason
):
    from perception_helpers import local_inputs

    estimate = local_inputs(A1_JOINT_DELTA)[0]
    parked = SimpleNamespace(ticks=0)

    def hold():
        parked.ticks += 1

    def read(_):
        now = 1 + parked.ticks / 60
        return SimpleNamespace(
            time_s=now,
            generation=0,
            valid=True,
            reason="",
            estimate=estimate if parked.ticks >= publication_tick else None,
        )

    runner = SimpleNamespace(
        observer=SimpleNamespace(
            binding=SimpleNamespace(
                config={"inspection": {"waypoints": [[0, 0, 0]]}, "warmup_s": 0}
            ),
            update=read,
        ),
        policy=SimpleNamespace(binding=None),
        io=SimpleNamespace(
            dt=1 / 60,
            observe=lambda: None,
            hold_step=hold,
            safety_reason=lambda _: "physical_stop" if parked.ticks == stop_tick else "",
        ),
    )
    _, observed_reason = B1Runner.inspect(runner, 3 / 60)
    assert parked.ticks == expected_ticks
    assert observed_reason.split(":")[0] == reason
