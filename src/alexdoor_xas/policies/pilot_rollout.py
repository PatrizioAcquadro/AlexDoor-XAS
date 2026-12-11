"""Prepare, record and report observed policy runs with independent physical telemetry."""

import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.perception.evaluation import json_safe
from alexdoor_xas.policies.b1 import B1Policy
from alexdoor_xas.policies.encoding import pilot_binding
from alexdoor_xas.policies.pilot_runtime import observed_pilot_runtime
from alexdoor_xas.policies.purdue import contact_status
from alexdoor_xas.policies.rollout import B1Runner, MatchedReplay
from alexdoor_xas.policies.temporal import TemporalConfig
from alexdoor_xas.qualification.pilot_evaluation import PilotEvaluation, physical_row
from alexdoor_xas.qualification.preparation import write_json
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.b1_runtime import array
from alexdoor_xas.recording.rollout import RolloutWriter
from alexdoor_xas.recording.teacher import simulated_feedback_contract

LEARNED = "learned_rollout_evaluation"


def rollout_purpose(args):
    """One classification for recording eligibility and the independent report."""
    if args.mode == "demonstrate":
        return "sensor_only_a1_demonstration"
    if args.reference_recording:
        return "operational_reference_diagnostic"
    if args.diagnostic_release_turn_deg is not None:
        return "observed_turn_withdrawal_diagnostic"
    if any(
        value is not None
        for value in (
            args.teacher_after_contact_s,
            args.teacher_at_approach_gap_m,
            args.teacher_at_turn_deg,
        )
    ):
        return "sensor_teacher_takeover_diagnostic"
    if args.reference_prefix_recording:
        return "observed_prefix_phase_diagnostic"
    if args.intermediate_state:
        return "intermediate_phase_diagnostic"
    if args.observed_ik_approach:
        return "observed_ik_acquisition_with_learned_push"
    return LEARNED


def _reference_policy(args, inspection, binding, robot):
    import h5py

    with h5py.File(args.reference_recording, "r") as source:
        if not bool(source.attrs.get("complete", False)):
            raise ValueError("Incomplete reference recording")
        metadata = json.loads(source["metadata"].attrs["episode"])
        if metadata["asset_id"] != args.asset_id:
            raise ValueError("Reference asset differs from the declared diagnostic")
        commands = source["commands"]
        times = commands["time_s"][:]
        # The recording contains inspection targets too. Reference actions
        # start after the runner's unchanged common inspection schedule.
        start = inspection["waypoints"][-1][0] + binding.config["warmup_s"]
        use = times >= start - 1e-8
        targets = commands["joint_target"][:][use]
        if targets.shape != (int(use.sum()), 7):
            raise ValueError("Reference commands require seven ordered arm targets")
        absolute_targets = source.attrs.get("action_semantics") == "absolute_joint_targets"
        actions = targets
        if not absolute_targets:
            measured = source["observations/joint_position"][: len(times)][use, :7]
            actions = targets - measured
        record = SimpleNamespace(times=times[use], actions=actions)
    dataset = SimpleNamespace(
        by_id=lambda _: record,
        binding=binding,
        robot_asset=robot,
        action_space=A1_JOINT_DELTA,
    )
    return MatchedReplay(dataset, "reference", absolute_joint_targets=absolute_targets)


def _diagnostic_prefix(args, env, protocol, case, io):
    if args.reference_prefix_recording is None:
        return None
    import h5py

    from alexdoor_xas.policies.act.execution import DiagnosticA1Prefix
    from alexdoor_xas.recording.sensor_a1 import PURPOSE, demonstration_prefix_actions

    with h5py.File(args.reference_prefix_recording, "r") as source:
        metadata = json.loads(source["metadata"].attrs["episode"])
        if (
            not bool(source.attrs.get("complete", False))
            or metadata["asset_id"] != args.asset_id
            or metadata.get("sim_dt") != env.cfg.sim.dt
        ):
            raise ValueError("Prefix requires a complete matched diagnostic source")
        if metadata.get("purpose") == PURPOSE:
            times, actions = demonstration_prefix_actions(
                source, metadata, case, args.reference_prefix_commands
            )
        else:
            if bool(source.attrs.get("full_task_eligible", True)):
                raise ValueError("Prefix requires a diagnostic source")
            times = source["commands/time_s"][:]
            targets = source["commands/joint_target"][:]
            actions = targets - source["observations/joint_position"][: len(times), :7]
        diagnostic_prefix = DiagnosticA1Prefix(
            times, actions, args.reference_prefix_commands, io.dt
        )
    if protocol["rollout_max_ticks"] <= args.reference_prefix_commands:
        raise ValueError("Phase budget must include actual ACT commands after the prefix")
    return diagnostic_prefix


def _prepare_runner(
    resources, env, args, protocol, robot, setup, inspection, config, case, recipe, purpose
):
    """Create one controller and register resources before further setup can fail."""
    teacher = args.mode == "demonstrate"
    reference_mode = args.reference_recording is not None
    takeover_mode = purpose == "sensor_teacher_takeover_diagnostic"
    binding = pilot_binding(
        inspection,
        depth_interval_m=(env.capture.near_m, env.capture.far_m),
        recipe=args.recipe,
    )
    retained_hold = recipe.get("retained_opening_hold", False)
    count_hold_ramp = recipe.get("count_observed_hold_ramp", False)
    hold_ramp_s = recipe.get("observed_hold_ramp_s", 0.0)
    if type(count_hold_ramp) is not bool or (
        count_hold_ramp and not (retained_hold and hold_ramp_s > 0)
    ):
        raise ValueError("Counting the hold ramp requires retained opening and a positive ramp")
    if type(retained_hold) is not bool or (
        retained_hold and not recipe.get("observed_hold_goal_deg")
    ):
        raise ValueError(
            "Retained opening requires a boolean selection and an observed opening goal"
        )

    def make_sensor_teacher(binding, io, motion):
        from alexdoor_xas.policies.a1_teacher import SensorA1Teacher

        # Plan within the existing calibrated loaded range, allowing the same
        # one-step motion and stopping travel checked independently at dispatch.
        teacher_setup = replace(setup, release_s=recipe.get("withdrawal_s", setup.release_s))
        return SensorA1Teacher(
            binding,
            robot,
            io.tool_fk.chain,
            io.calibration["root_world"],
            io.safety.checks.contact_monitor,
            teacher_setup,
            io.dt,
            motion.planning_bounds,
            io.delivered_target_pose,
            array(env._normal_transport_stiffness)[0],
            resolve_tangent=recipe.get("resolve_loaded_tangent", False),
            resolve_acquisition_tangent=recipe.get("resolve_acquisition_tangent", False),
            follow_normal=recipe.get("follow_loaded_normal", False),
            align_contact_normal=recipe.get("align_contact_normal", False),
            loaded_wrist_rate_rad_s=recipe.get("loaded_wrist_rate_rad_s"),
            hold_goal_deg=recipe.get("observed_hold_goal_deg"),
            retained_opening_hold=retained_hold,
            count_hold_ramp=count_hold_ramp,
            hold_ramp_s=hold_ramp_s,
            push_pace_deg_s=recipe.get("observed_push_pace_deg_s"),
            limit_pressure_rate=recipe.get("limit_loaded_pressure_rate", False),
            windowed_pressure_feedback=recipe.get("windowed_pressure_feedback", False),
            transport_surface_motion=recipe.get("transport_loaded_surface_motion", False),
            settling_force_n=recipe.get("estimated_settling_force_n"),
            use_settling_admittance=recipe.get("use_settling_admittance", False),
            match_settling_normal=recipe.get("match_settling_normal", False),
            match_push_normal=recipe.get("match_push_normal", False),
            external_withdrawal=takeover_mode and args.release_checkpoint is not None,
            loaded_position_bounds=motion.loaded_position_bounds()
            if recipe.get("increment_loaded_setpoint")
            else None,
            anchored_release=recipe.get("anchored_release", False),
            delivered_arm_target=io.delivered_arm_target,
            trapezoidal_withdrawal=recipe.get("trapezoidal_withdrawal", False),
            withdrawal_distance_m=recipe.get("withdrawal_distance_m"),
            reanchor_precontact=args.observed_ik_approach,
        )

    startup = None
    action_space = A1_JOINT_DELTA
    if args.temporal_act:
        if args.intermediate_state:
            from alexdoor_xas.qualification.temporal_loaded_start import loaded_phase_startup

            startup = loaded_phase_startup(
                env,
                setup,
                args.intermediate_state,
                asset_id=args.asset_id,
                output=args.output / "loaded-initialization",
            )
        if env.cfg.decimation != 4:
            raise ValueError("Temporal learned evaluation requires qualified 240 Hz physics")
    elif reference_mode:
        policy = _reference_policy(args, inspection, binding, robot)
    elif not teacher:
        policy = B1Policy.from_checkpoint(
            args.checkpoint,
            args.family,
            binding=binding,
            runtime_asset=robot,
            device="cuda:0",
            num_inference_steps=protocol["ddim_steps"],
        )
        action_space = policy.action_space

    observer, io, geometry, motion, load_log, contact_log = observed_pilot_runtime(
        env,
        binding,
        robot,
        setup,
        args.operational_recipe,
        args.output,
        action_space,
        initialization_s=setup.intermediate_preroll_s if args.intermediate_state else None,
    )
    for resource in (geometry, contact_log, load_log, motion):
        resources.callback(resource.close)
    binding = observer.binding
    if teacher:
        policy = make_sensor_teacher(binding, io, motion)
    if args.temporal_act:
        from alexdoor_xas.policies.act.execution import temporal_a1_runner
        from alexdoor_xas.policies.act.native_temporal import NativeTemporalEvents

        events = None if args.full_a1_act else NativeTemporalEvents(env, config)
        diagnostic_prefix = _diagnostic_prefix(args, env, protocol, case, io)
        takeover = None
        if takeover_mode:
            from alexdoor_xas.policies.act.execution import (
                ObservedApproachTakeover,
                ObservedContactTakeover,
            )

            demonstrator = make_sensor_teacher(binding, io, motion)
            if args.teacher_at_approach_gap_m is not None:
                takeover = ObservedApproachTakeover(demonstrator, args.teacher_at_approach_gap_m)
            elif args.teacher_at_turn_deg is not None:
                takeover = ObservedContactTakeover(demonstrator, turn_deg=args.teacher_at_turn_deg)
            else:
                takeover = ObservedContactTakeover(demonstrator, args.teacher_after_contact_s)
        if args.full_a1_act:
            from alexdoor_xas.policies.act.full_a1 import full_task_runner

            runner = full_task_runner(
                args.checkpoint,
                observer,
                io,
                motion,
                max_speed=setup.max_joint_speed if args.limit_a1_setpoints else None,
            )
        else:
            runner = temporal_a1_runner(
                args.checkpoint,
                observer,
                io,
                config=config,
                episode_id=args.output.name,
                events=events,
                feedback_contract=simulated_feedback_contract(env),
                admission_source=motion,
                startup=startup,
                diagnostic_prefix=diagnostic_prefix,
                contact_takeover=takeover,
                push_checkpoint=args.push_checkpoint,
                joint_push_checkpoint=args.joint_push_checkpoint,
                late_push_checkpoint=args.late_push_checkpoint,
                late_push_turn_deg=args.late_push_turn_deg,
                additional_push_stages=args.push_stages[1:],
            )
    else:
        runner = B1Runner(
            policy,
            observer,
            io,
            n_action_steps=1 if teacher else None if reference_mode else protocol["replan_ticks"],
            admission_source=motion,
        )
    if args.observed_ik_approach:
        runner.joint_approach = make_sensor_teacher(binding, io, motion)
    _configure_motion(runner, args, setup, robot, recipe, purpose)
    return runner, geometry


def _configure_motion(runner, args, setup, robot, a1_recipe, purpose):
    io, motion = runner.io, runner.admission_source
    teacher = args.mode == "demonstrate"
    retained_hold = a1_recipe.get("retained_opening_hold", False)
    follow_turn = a1_recipe.get("follow_observed_panel_turn", False)
    if not isinstance(follow_turn, bool) and follow_turn != "when_lagging":
        raise ValueError("Use true, false or when_lagging for panel turn tracking")
    if args.temporal_act or teacher:
        from alexdoor_xas.policies.observed_a1 import ObservedOpening

        coast_time = a1_recipe.get("release_coast_time_s")
        if coast_time is not None and (
            purpose not in (LEARNED, "observed_ik_acquisition_with_learned_push")
            or not args.temporal_act
            or (args.release_checkpoint is None and not args.full_a1_act)
        ):
            raise ValueError("Coasting withdrawal requires an ordinary learned release")
        runner.observed_opening = ObservedOpening(
            setup,
            io.dt,
            opening_goal_deg=a1_recipe["observed_hold_goal_deg"] if retained_hold else None,
            hold_ramp_s=a1_recipe.get("observed_hold_ramp_s", 0.0)
            if a1_recipe.get("count_observed_hold_ramp")
            else 0.0,
            coast_time_s=coast_time,
            passive_finish=args.full_a1_act,
            track_panel_turn=bool(follow_turn),
        )
    if args.joint_approach_checkpoint:
        from alexdoor_xas.policies.joint_approach import JointApproach

        runner.joint_approach = JointApproach(args.joint_approach_checkpoint, robot, io.dt)
    panel_yaw_step = None
    if follow_turn:
        opening = runner.observed_opening
        if not args.align_learned_tool or opening is None:
            raise ValueError("Panel turn tracking requires wrist alignment and an opening observer")
        panel_yaw_step = partial(
            opening.panel_yaw_step, max_rate=a1_recipe["material_angular_speed_rad_s"]
        )
    support_weak_load = a1_recipe.get("support_weak_load", False)
    if support_weak_load and not a1_recipe.get("align_paced_wrist"):
        raise ValueError("Weak-load support requires paced wrist alignment")
    if args.align_learned_tool:
        from alexdoor_xas.policies.panel_alignment import PanelAlignment

        runner.panel_alignment = PanelAlignment(
            io,
            setup,
            contact_only=args.align_learned_tool in ("contact", "hold"),
            opening=runner.observed_opening if args.align_learned_tool == "hold" else None,
            panel_yaw_step=panel_yaw_step,
            follow_only_when_lagging=follow_turn == "when_lagging",
            support_weak_load=support_weak_load,
        )
    if args.calibrated_push_posture:
        runner.push_posture = motion.supported_push_target
    if pacing := a1_recipe.get("pace_loaded_tracking"):
        if not args.calibrated_push_posture:
            raise ValueError("Loaded tracking pacing requires calibrated push posture")
        if pacing is not True and pacing not in ("chunk_history", "measured_and_predicted"):
            raise ValueError(
                "Use true, chunk_history or measured_and_predicted for loaded tracking pacing"
            )
        history_ticks = runner.policy.chunk_size if pacing == "chunk_history" else None
        runner.push_tracking = partial(
            motion.pace_tracking_target,
            history_ticks=history_ticks,
            allow_stalled_wrist=pacing == "measured_and_predicted",
        )
    if a1_recipe.get("align_paced_wrist"):
        if not args.calibrated_push_posture or not args.align_learned_tool:
            raise ValueError("Paced wrist alignment requires calibrated posture and tool alignment")
        runner.push_posture = partial(motion.supported_push_target, align=runner.panel_alignment)
    if args.release_checkpoint is not None:
        from alexdoor_xas.policies.joint_release import JointRelease

        if not retained_hold:
            raise ValueError("Learned withdrawal requires an observed retained-opening goal")
        runner.joint_release = JointRelease(
            args.release_checkpoint,
            diagnostic_turn_deg=args.diagnostic_release_turn_deg,
            track_measured_fingers=a1_recipe.get("track_measured_withdrawal", False),
            compensate_preload=a1_recipe.get("compensate_withdrawal_preload", False),
        )


def _open_recording(resources, env, args, robot, inspection, split, config, case, runner, purpose):
    policy, binding, io = runner.policy, runner.observer.binding, runner.io
    prefix_mode = args.reference_prefix_recording is not None
    recording = RolloutWriter(
        args.output / "rollout.hdf5",
        dict(
            episode_id=args.output.name,
            observation_config=config.to_dict(),
            asset_id=args.asset_id,
            split=split,
            condition=case["condition"],
            seed=case["seed"],
            lighting_scale=case["lighting"]["scale"],
            physics_profile=case["physics_profile"],
            geometry_clock=case.get("geometry_clock"),
            joint_names=list(env.robot.joint_names),
            clock_semantics="native_synchronous_simulation",
            sim_dt=env.cfg.sim.dt,
            purpose=purpose,
            intermediate_state=str(args.intermediate_state) if args.intermediate_state else None,
            full_task_eligible=purpose == LEARNED,
            reference_recording=str(args.reference_recording) if args.reference_recording else None,
            reference_prefix_recording=str(args.reference_prefix_recording)
            if prefix_mode
            else None,
            reference_prefix_commands=args.reference_prefix_commands if prefix_mode else None,
            calibrated_push_posture=args.calibrated_push_posture,
            **({"observed_ik_approach": True} if args.observed_ik_approach else {}),
            joint_approach_checkpoint=str(args.joint_approach_checkpoint)
            if args.joint_approach_checkpoint
            else None,
            teacher_after_contact_s=args.teacher_after_contact_s,
            teacher_at_approach_gap_m=args.teacher_at_approach_gap_m,
            teacher_at_turn_deg=args.teacher_at_turn_deg,
            diagnostic_release_turn_deg=args.diagnostic_release_turn_deg,
            inspection=inspection,
            control_dt=io.dt,
            family=args.family,
            checkpoint=str(args.checkpoint),
            **(
                {"joint_push_checkpoint": str(args.joint_push_checkpoint)}
                if args.joint_push_checkpoint
                else {}
            ),
            **({"push_checkpoint": str(args.push_checkpoint)} if args.push_checkpoint else {}),
            **(
                dict(
                    late_push_checkpoint=str(args.late_push_checkpoint),
                    late_push_turn_deg=args.late_push_turn_deg,
                    push_stages=[(deg, str(path)) for deg, path in args.push_stages],
                )
                if args.late_push_checkpoint
                else {}
            ),
            **(
                {"release_checkpoint": str(args.release_checkpoint)}
                if args.release_checkpoint
                else {}
            ),
            action_space=policy.action_space,
            binding=binding.to_dict(),
            robot_asset=robot.to_dict(),
            robot_joint_names=list(env.robot.joint_names),
        ),
        io.calibration,
        control_dt=io.dt,
        image_period_s=binding.config["encoding"]["period_s"],
        image_compression=None if args.rollout_compression == "none" else args.rollout_compression,
    )
    resources.callback(recording.close)
    recording.file["metadata"].attrs["feedback_contract"] = json.dumps(
        simulated_feedback_contract(env)
    )
    recording.file["commands"].attrs["kind_codes"] = json.dumps(
        dict(inspection_hold=0, joints=1, delta=2, pose=3)
    )
    return recording


def _evaluators(args, env, setup, io, retained_hold):
    teacher = args.mode == "demonstrate"
    reference_mode = args.reference_recording is not None
    evaluation = material_evaluation = None
    if args.expert_reference is not None:
        reference = json.loads(args.expert_reference.read_text())
        if (
            reference["asset_id"] != args.asset_id
            or reference["status"] != "qualified"
            or reference.get("criteria_unchanged") is not True
        ):
            raise ValueError("Independent reference differs from the frozen matched pilot")
        if teacher or args.temporal_act and not args.intermediate_state:
            from alexdoor_xas.qualification.pilot_reference import require_matched_reference

            require_matched_reference(reference, args.output, args.asset_id)
        score_options = dict(
            native_samples=env.cfg.decimation,
            require_stabilization=args.temporal_act or reference_mode or teacher,
        )
        material_evaluation = PilotEvaluation(
            setup, reference["theta_expert_d"], io.dt, **score_options
        )
        evaluation = PilotEvaluation(
            setup,
            reference["theta_expert_d"],
            io.dt,
            prescribed_material=not (args.temporal_act or teacher),
            retained_opening_hold=retained_hold,
            **score_options,
        )
    return evaluation, material_evaluation


def _controller_report(args, runner, recipe):
    policy, motion = runner.policy, runner.admission_source
    follow_turn = recipe.get("follow_observed_panel_turn", False)
    support_weak_load = recipe.get("support_weak_load", False)
    push_transitions = []
    for i, (threshold, path) in enumerate(args.push_stages):
        when, turn = (
            runner.late_push_switches[i] if i < len(runner.late_push_switches) else (None, None)
        )
        push_transitions.append(
            dict(
                checkpoint=str(path),
                observed_turn_trigger_deg=threshold,
                switch_time_s=when,
                observed_turn_deg=turn,
            )
        )
    return dict(
        **(
            dict(late_push=push_transitions[0], push_transitions=push_transitions)
            if push_transitions
            else {}
        ),
        **(
            dict(
                release_checkpoint=str(args.release_checkpoint),
                release_switch_time_s=runner.joint_release.started_s,
                release_park_time_s=runner.joint_release.parked_s,
                release_coast_time_s=runner.observed_opening.coast_time_s,
                release_forecast_deg=runner.observed_opening.forecast_deg,
                observed_opening_goal_deg=runner.observed_opening.goal_deg,
            )
            if args.release_checkpoint
            else dict(
                full_a1_act=True,
                target_bounds_rad=policy.target_bounds.tolist()
                if args.limit_a1_setpoints
                else None,
                limited_predictions=policy.limited_predictions,
                withdrawal_reference="last_confirmed_contact",
                release_switch_time_s=runner.observed_opening.coast_anchor_s,
                release_coast_time_s=runner.observed_opening.coast_time_s,
                observed_opening_goal_deg=runner.observed_opening.goal_deg,
            )
            if args.full_a1_act
            else {}
        ),
        **(
            dict(
                push_checkpoint=str(args.push_checkpoint) if args.push_checkpoint else None,
                push_switch_time_s=runner.push_switch_time_s,
                joint_approach_checkpoint=str(args.joint_approach_checkpoint)
                if args.joint_approach_checkpoint
                else None,
                calibrated_push_posture=args.calibrated_push_posture,
                tool_alignment_mode=args.align_learned_tool,
                aligned_tool_updates=runner.panel_alignment.updates
                if args.align_learned_tool
                else 0,
                paced_wrist_updates=runner.panel_alignment.paced_updates
                if args.align_learned_tool
                else 0,
                push_posture_updates=runner.posture_updates,
                panel_yaw_requests=runner.panel_alignment.panel_yaw_requests
                if follow_turn
                else None,
                weak_contact_updates=runner.panel_alignment.weak_contact_updates
                if support_weak_load
                else None,
                max_requested_panel_yaw_step_rad=runner.panel_alignment.max_requested_panel_yaw_step_rad
                if follow_turn
                else None,
                tracking_pace_updates=motion.tracking_updates,
                joint_push_checkpoint=str(args.joint_push_checkpoint)
                if args.joint_push_checkpoint
                else None,
            )
            if args.push_checkpoint
            or args.joint_push_checkpoint
            or args.calibrated_push_posture
            or args.align_learned_tool
            else {}
        ),
    )


def rollout_outcome(args, result, physical_result, observed_ik_commands):
    """Keep diagnostic completion, teacher success and autonomous success distinct."""
    purpose = rollout_purpose(args)
    teacher = args.mode == "demonstrate"
    reference = teacher or args.reference_recording is not None
    if physical_result is None:
        passed = False
        learned = 0 if reference else result.control_steps - observed_ik_commands
        references = result.control_steps if reference else 0
    else:
        passed = physical_result["reference_cycle_success" if reference else "task_success"]
        learned = physical_result["learned_commands"]
        references = physical_result["reference_commands"]
    if args.temporal_act or teacher:
        passed = passed and result.reason == "observed_task_complete"
    return dict(
        passed=bool(passed and (reference or purpose == LEARNED)),
        intermediate_phase_success=bool(passed and args.intermediate_state),
        full_task_eligible=purpose == LEARNED,
        termination=result.reason,
        learned_commands=learned,
        reference_commands=references,
        physical_evaluation="unavailable_frozen_reference"
        if physical_result is None
        else physical_result,
        qualification=False,
    )


def rollout(env, args, protocol, robot, setup, inspection, split):
    """Own setup and teardown even when a checkpoint or an evidence file fails to open."""
    case = json.loads((args.output / "runtime.json").read_text())
    recipe = (
        json.loads(args.operational_recipe.read_text())
        if args.mode == "demonstrate" or args.temporal_act
        else {}
    )
    purpose = rollout_purpose(args)
    config = TemporalConfig(
        static_time_s=0.0 if args.intermediate_state else float(inspection["waypoints"][-1][0]),
        depth_interval_m=(env.capture.near_m, env.capture.far_m),
    )
    with ExitStack() as resources:
        runner, geometry = _prepare_runner(
            resources, env, args, protocol, robot, setup, inspection, config, case, recipe, purpose
        )
        recording = _open_recording(
            resources, env, args, robot, inspection, split, config, case, runner, purpose
        )
        return _execute(
            resources, env, args, protocol, setup, case, recipe, runner, geometry, recording
        )


def _record_feedback(env, recording, native_contacts, peak_torque):
    """Write separate robot and evaluator streams on the native physics clock."""
    robot_rows, evaluator_rows = [], []
    for sample, contact in zip(env.load_samples, env.contact_history, strict=True):
        fb = sample.feedback
        if fb.torque_nm is not None and fb.healthy:
            peak_torque = max(peak_torque or 0.0, float(np.abs(fb.torque_nm).max()))
        robot_rows.append(
            dict(
                time_s=np.float64(fb.timestamp_s),
                available_s=np.float64(fb.available_s),
                present=np.bool_(fb.torque_nm is not None),
                healthy=np.bool_(fb.healthy),
                torque_nm=np.full(7, np.nan)
                if fb.torque_nm is None
                else np.asarray(fb.torque_nm, dtype=np.float64),
                expected_torque_nm=sample.expected_torque_nm,
                jacobian_world=sample.jacobian_world,
                joint_position=sample.q,
                joint_velocity=sample.dq,
                joint_acceleration=sample.ddq,
            )
        )
        intended = [c for c in contact["contacts"] if c["category"] in ("positive", "negative")]
        evaluator_rows.append(
            dict(
                time_s=np.float64(fb.timestamp_s),
                forbidden=np.bool_(contact["forbidden"]),
                normal_force_n=np.float64(sum(abs(c["force_n"]) for c in intended)),
                minimum_separation_m=np.float64(
                    min((c["separation_m"] for c in intended), default=np.nan)
                ),
            )
        )
        native_contacts.write(
            json.dumps(
                dict(
                    time_s=fb.timestamp_s,
                    contact=contact,
                    robot_feedback=dict(
                        source=fb.source,
                        semantics=fb.semantics,
                        reason=fb.reason,
                        joint_names=fb.joint_names,
                        units=fb.units,
                        sign_convention=fb.sign_convention,
                    ),
                ),
                allow_nan=False,
            )
            + "\n"
        )
    recording.feedback(robot_rows, evaluator_rows)
    return peak_torque


def _execute(resources, env, args, protocol, setup, case, a1_recipe, runner, geometry, recording):
    """Pair each submitted target with its measured state before independent scoring."""
    native_contacts = resources.enter_context(
        (args.output / "evaluator-native-contacts.jsonl").open("x")
    )
    evaluator_states = resources.enter_context(
        (args.output / "evaluator-control-state.jsonl").open("x")
    )
    purpose = rollout_purpose(args)
    observer, policy, io = runner.observer, runner.policy, runner.io
    teacher = args.mode == "demonstrate"
    reference_mode = args.reference_recording is not None
    prefix_mode = args.reference_prefix_recording is not None
    takeover_mode = purpose == "sensor_teacher_takeover_diagnostic"
    retained_hold = a1_recipe.get("retained_opening_hold", False)
    evaluation, material_evaluation = _evaluators(args, env, setup, io, retained_hold)
    pending = None
    applied_evaluation_goal = None
    peak_angle = peak_force = 0.0
    peak_torque = None
    observed_ik_commands = 0

    def record_step(command, goal):
        nonlocal pending, applied_evaluation_goal, observed_ik_commands
        if pending is not None:
            raise RuntimeError("unrecorded_control_step")
        request = np.full(12, np.nan)
        kind, width, stage = 0, 0, "inspect"
        guided = bool(
            command is not None
            and args.observed_ik_approach
            and runner.policy.contact_push.switch_time_s is None
        )
        observed_ik_commands += int(guided)
        if command is not None:
            kind = {"joints": 1, "delta": 2, "pose": 3}[command.kind]
            value = (
                np.r_[command.value.origin, command.value.rot.flatten()]
                if command.kind == "pose"
                else np.asarray(command.value)
            )
            width, stage = len(value), policy.phase if teacher else command.stage
            if takeover_mode and policy.reference_command:
                stage = policy.contact_takeover.teacher.phase
            if guided:
                stage = runner.joint_approach.phase
            request[:width] = value
        # FK of the targets actually submitted, including A1. This is a robot
        # model quantity for recording/evaluation, never a replacement command.
        applied_joints = array(env.capture.sample.joint_position)[0].copy()
        applied_joints[:7] = array(env.targets)[0, env.arm_ids]
        applied_evaluation_goal = io.tool_fk(applied_joints, io.calibration)
        pending = dict(
            # Retain the setter's actual pre-dispatch clock. Subtracting dt
            # from the post-step clock can change strict previous-target joins.
            time_s=np.float64(env.command_event["request_s"]),
            kind=np.int8(kind),
            request=request,
            request_width=np.int8(width),
            learned=np.bool_(
                command is not None
                and not teacher
                and not reference_mode
                and not getattr(policy, "reference_command", False)
                and not getattr(io, "initializing_phase", False)
                and not guided
            ),
            reference=np.bool_(
                command is not None
                and (teacher or reference_mode or getattr(policy, "reference_command", False))
            ),
            submitted_tool_position=np.full(3, np.nan) if goal is None else goal.origin.copy(),
            submitted_tool_rotation=np.full((3, 3), np.nan) if goal is None else goal.rot.copy(),
            stage=np.int8(-1 if stage is None else PHASES.index(stage)),
            # Snapshot while these are still the applied controller targets.
            joint_target=array(env.targets)[0].copy(),
            effort_target_nm=array(env.robot.data.joint_effort_target)[0].copy(),
            applied_tool_position=applied_evaluation_goal.origin.copy(),
            applied_tool_rotation=applied_evaluation_goal.rot.copy(),
        )

    def record_observation(sensor, observed):
        nonlocal pending, applied_evaluation_goal, peak_angle, peak_force, peak_torque
        position, quaternion = [array(v)[0] for v in env.tool_pose()]
        recording.observe(
            sensor,
            observed,
            dict(
                robot_joint_position=array(env.robot.data.joint_pos)[0],
                robot_joint_velocity=array(env.robot.data.joint_vel)[0],
                actual_tool_position=position,
                actual_tool_rotation=Rotation.from_quat(quaternion).as_matrix(),
            ),
            geometry_submitted=getattr(geometry, "last_submitted_s", None) == sensor["time_s"],
        )
        # Independent truth is persisted only here, never passed back to IO or
        # the observer. Native contact records keep their original categories.
        independent = dict(
            time_s=float(sensor["time_s"]),
            native_door_angle_rad=float(array(env.door.data.joint_pos)[0, 0]),
            native_door_speed_rad_s=float(array(env.door.data.joint_vel)[0, 0]),
        )
        peak_angle = max(peak_angle, abs(independent["native_door_angle_rad"]))
        if pending is not None:
            physical = physical_row(
                env,
                env.cfg.prepared_door,
                setup,
                float(sensor["time_s"]),
                applied_evaluation_goal,
                learned_command=bool(pending["learned"]),
                reference_command=bool(pending["reference"]),
            )
            if material_evaluation is not None:
                material_evaluation.update(physical)
            if retained_hold and (teacher or (takeover_mode and pending["reference"])):
                physical["release_phase"] = pending["stage"] in (
                    PHASES.index("release"),
                    PHASES.index("stabilize"),
                )
            peak_force = max(peak_force, max(physical["native_force_n"]))
            independent.update(evaluation.update(physical) if evaluation is not None else physical)
        evaluator_states.write(json.dumps(json_safe(independent), allow_nan=False) + "\n")
        if pending is not None:
            recording.command({k: v for k, v in pending.items() if k != "reference"})
            peak_torque = _record_feedback(env, recording, native_contacts, peak_torque)
            pending = applied_evaluation_goal = None

    io.step_recorder = record_step
    # Passive evaluator telemetry is never returned to the observer, policy or monitor.
    rows, costs, cycle_ms, encoding_ms, recording_ms = [], [], [], [], []
    hold = io.hold_step
    update = observer.update
    last_completed = None
    last_perception = last_perception_clock = None

    def measured_update(sensor):
        nonlocal last_completed, last_perception, last_perception_clock
        begin = perf_counter()
        try:
            result = update(sensor)
        except BaseException:
            # Preserve the observation after a real step even if preprocessing
            # fails; no feature support is invented for that state.
            record_observation(
                sensor,
                SimpleNamespace(
                    time_s=float(sensor["time_s"]),
                    frame=int(sensor["frame"]),
                    generation=observer.generation,
                    feature_support=None,
                ),
            )
            raise
        observer_end = perf_counter()
        publication = geometry.last_publication
        if publication is not None:
            clock = (
                observer.generation,
                int(publication[1]["frame"]),
                geometry.diagnostics.get("frame_transports"),
            )
            if clock != last_perception_clock or (
                geometry.engine.failed and (last_perception or {}).get("state") != "session_failed"
            ):
                from copy import deepcopy

                # The runner invalidates/reset geometry when it stops. Keep the
                # last published diagnostic, without touching policy observations.
                last_perception = deepcopy(geometry.diagnostics)
                last_perception_clock = clock
        record_observation(sensor, result)
        end = perf_counter()
        encoding_ms.append((observer_end - begin) * 1000)
        recording_ms.append((end - observer_end) * 1000)
        if last_completed is not None:
            cycle_ms.append((end - last_completed) * 1000)
        last_completed = end
        return result

    def measured_hold():
        begin = perf_counter()
        hold()
        costs.append((perf_counter() - begin) * 1000)
        _, force, _ = contact_status(env.contact_history, setup.force_limit_n)
        rows.append(
            [
                env.capture.sample.time_s,
                float(array(env.door.data.joint_pos)[0, 0]),
                force,
                float(np.max(np.abs(io.robot_feedback().torque_nm))),
            ]
        )

    io.hold_step = measured_hold
    observer.update = measured_update
    predict, prediction_ms = (None if teacher or reference_mode else policy.predict), []
    replan_times, replan_wall_times, image_ages, state_ages = [], [], [], []

    def measured_predict(features, **options):
        # Preserve the actual causal vector before inference, even if it fails.
        # These diagnostic files never feed the policy, admission or controller.
        first = not prediction_ms
        if first:
            sample = env.capture.sample
            np.savez_compressed(
                args.output / "first-policy-input.npz",
                **(features["obs"] if args.temporal_act else dict(features=features)),
                time_s=np.float64(sample.time_s),
                frame=np.int64(sample.frame),
            )
            write_json(
                args.output / "policy-backend.json",
                dict(
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32,
                    cudnn_benchmark=torch.backends.cudnn.benchmark,
                    mha_fastpath=torch.backends.mha.get_fastpath_enabled(),
                    inference_mode=torch.is_inference_mode_enabled(),
                    grad_enabled=torch.is_grad_enabled(),
                    cuda_autocast=torch.is_autocast_enabled("cuda"),
                    features_dtype="temporal_dict"
                    if args.temporal_act
                    else str(np.asarray(features).dtype),
                    rgb_stride=list(sample.rgb.stride()),
                    depth_stride=list(sample.depth_m.stride()),
                ),
            )
        begin = perf_counter()
        chunk = predict(features, **options)
        prediction_ms.append((perf_counter() - begin) * 1000)
        if args.temporal_act:
            now = float(features["decision_time_s"])
            replan_times.append(now)
            replan_wall_times.append(begin)
            image_ages.append(now - float(features["image_times"][-1, 0]))
            # Current q and dq are mandatory at every temporal query.
            state_ages.append(now - float(features["robot_times"][-1, :2, 0].min()))
        if first:
            np.save(args.output / "first-policy-prediction.npy", chunk, allow_pickle=False)
        return chunk

    if not (teacher or reference_mode):
        policy.predict = measured_predict
    delayed_geometry = (
        geometry is not None and case.get("geometry_clock") == "measured_processing_delay"
    )
    inspection_wait = 0.0
    if delayed_geometry and (teacher or args.temporal_act):
        inspection_wait = float(a1_recipe.get("inspection_geometry_wait_s", setup.horizon_s))
        if not 0 < inspection_wait <= setup.horizon_s:
            raise ValueError("Inspection geometry wait must fit within the episode horizon")
    try:
        result = runner.run(
            max_ticks=(policy.control_ticks if reference_mode else protocol["rollout_max_ticks"]),
            seed=protocol["inference_seed"],
            prepare_observer=geometry.engine.prepare if delayed_geometry else None,
            geometry_wait_s=inspection_wait,
        )
        physical_result = None if evaluation is None else evaluation.result()
        outcome = rollout_outcome(args, result, physical_result, observed_ik_commands)
        write_json(
            args.output / "runner-result.json",
            dict(
                runner=asdict(result),
                physical_evaluation=physical_result,
                recording_observations=recording.count,
            ),
        )
        if recording.count:
            recording.finish(outcome)
        else:
            recording.finish_unavailable(outcome)
        recording_complete = bool(recording.file.attrs["complete"])

    finally:
        try:
            from alexdoor_xas.perception.evaluation import write_json as write_perception_json

            write_perception_json(
                args.output / "operational-perception-terminal.json",
                geometry.diagnostics if last_perception is None else last_perception,
            )
        except (TypeError, ValueError) as error:
            write_json(
                args.output / "operational-perception-terminal.json",
                dict(available=False, reason=repr(error)),
            )
    stop_time = env._time_s
    assert io.env._pending_pose is None and io.env._pending_joints is None
    np.testing.assert_array_equal(array(env.robot.data.joint_pos), array(env.targets))
    env.sim.stage.Export(str(args.output / "scene.usda"))
    Image.fromarray(array(env.capture.sample.rgb)[0]).save(args.output / "terminal.png")
    np.savez_compressed(
        args.output / "trace.npz",
        values=rows,
        hold_cycle_ms=costs,
        inspection_cycle_ms=cycle_ms,
        observer_update_ms=encoding_ms,
        recording_ms=recording_ms,
        replan_sim_time_s=replan_times,
        replan_wall_interval_s=np.diff(replan_wall_times),
        prediction_wall_ms=prediction_ms,
        replan_rgbd_age_s=image_ages,
        replan_encoder_age_s=state_ages,
    )
    replan_ticks = (
        1 if args.full_a1_act else policy.policy.n_action_steps if args.temporal_act else None
    )
    return dict(
        passed=outcome["passed"],
        recording_complete=recording_complete,
        intermediate_phase_success=outcome["intermediate_phase_success"],
        full_task_eligible=outcome["full_task_eligible"],
        intermediate_state=str(args.intermediate_state) if args.intermediate_state else None,
        physical_evaluation=physical_result,
        prescribed_material_evaluation=material_evaluation.result()
        if material_evaluation
        else None,
        runner=asdict(result),
        family=args.family,
        action_space=policy.action_space,
        checkpoint=str(args.checkpoint),
        **_controller_report(args, runner, a1_recipe),
        **(
            dict(
                rollout_max_ticks=protocol["rollout_max_ticks"],
                inference_seed=protocol["inference_seed"],
            )
            if args.full_a1_act
            else {}
        ),
        scope="operational_rollout_attempt_no_admission_bypass" if purpose == LEARNED else purpose,
        reference_recording=str(args.reference_recording) if reference_mode else None,
        reference_commands=outcome["reference_commands"],
        reference_prefix_recording=str(args.reference_prefix_recording) if prefix_mode else None,
        reference_prefix_commands=args.reference_prefix_commands if prefix_mode else None,
        sensor_teacher=teacher,
        teacher_after_contact_s=args.teacher_after_contact_s,
        teacher_at_approach_gap_m=args.teacher_at_approach_gap_m,
        teacher_at_turn_deg=args.teacher_at_turn_deg,
        diagnostic_release_turn_deg=args.diagnostic_release_turn_deg,
        reference_cycle_success=(
            False if physical_result is None else physical_result["reference_cycle_success"]
        ),
        inspection_ticks=len(rows),
        **(
            dict(
                observed_ik_commands=observed_ik_commands,
                observed_ik_reanchor_m=runner.joint_approach.precontact_reanchor_m,
            )
            if args.observed_ik_approach
            else {}
        ),
        policy_commands=outcome["learned_commands"],
        retained_inputs="rollout.hdf5",
        rollout_image_compression=args.rollout_compression,
        first_policy_input="first-policy-input.npz" if prediction_ms else None,
        first_policy_prediction="first-policy-prediction.npy" if prediction_ms else None,
        policy_backend="policy-backend.json" if prediction_ms else None,
        prediction_queries=len(prediction_ms),
        prediction_total_s=sum(prediction_ms) / 1000,
        prediction_p50_ms=float(np.median(prediction_ms)) if prediction_ms else None,
        prediction_p95_ms=float(np.percentile(prediction_ms, 95)) if prediction_ms else None,
        replan_timing=(
            dict(
                clock="synchronous_simulation",
                period_s=replan_ticks * io.dt,
                queries=len(replan_times),
                # In synchronous simulation wall time cannot advance the robot.
                inference_wall_over_budget=sum(
                    ms > 1000 * replan_ticks * io.dt for ms in prediction_ms
                ),
                end_to_end_wall_intervals_over_budget=int(
                    (np.diff(replan_wall_times) > replan_ticks * io.dt).sum()
                ),
                skipped_simulated_replans=int(
                    np.maximum(
                        np.rint(np.diff(replan_times) / (replan_ticks * io.dt)) - 1,
                        0,
                    ).sum()
                ),
                newest_rgbd_age_max_s=max(image_ages, default=None),
                newest_encoder_age_max_s=max(state_ages, default=None),
            )
            if args.temporal_act
            else None
        ),
        retained_native_contacts="evaluator-native-contacts.jsonl",
        retained_evaluator_states="evaluator-control-state.jsonl",
        observed_geometry_available=True,
        load_source_available=True,
        action_admission_source_available=True,
        safety_detail=io.safety.checks.last_failure,
        operational_recipe=str(args.operational_recipe),
        operational_admission="operational-admission.jsonl",
        operational_load="operational-load.jsonl",
        operational_perception_terminal="operational-perception-terminal.json",
        frozen_target_stop=True,
        stop_sim_time_s=stop_time,
        progress_max_deg=float(np.rad2deg(peak_angle)),
        evaluator_peak_normal_force_n=peak_force,
        measured_joint_torque_abs_max_nm=peak_torque,
        released=False if physical_result is None else physical_result["released"],
        release_attempted=False
        if physical_result is None
        else physical_result["release_attempted"],
        hold_cycle_p50_ms=float(np.median(costs)) if costs else None,
        hold_cycle_p95_ms=float(np.percentile(costs, 95)) if costs else None,
        hold_cycle_max_ms=max(costs, default=None),
        inspection_cycle_p50_ms=float(np.median(cycle_ms)) if cycle_ms else None,
        inspection_cycle_p95_ms=float(np.percentile(cycle_ms, 95)) if cycle_ms else None,
        inspection_cycle_max_ms=max(cycle_ms, default=None),
        contact_rollout_ready=False,
    )
