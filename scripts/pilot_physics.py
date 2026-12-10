#!/usr/bin/env python
"""Bounded teacher collection, command replay and operational policy startup."""

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter, time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.qualification.interruption import (  # noqa: E402
    collection_termination_reason,
    install_interruption,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def screen_initial_state(env, door, setup, output):
    """Audit a parked nominal reset, then measure its unloaded stop before collection."""
    import numpy as np
    from PIL import Image

    from alexdoor_xas.qualification.clearance import DoorClearance
    from alexdoor_xas.qualification.limits import within_float32_joint_limits
    from alexdoor_xas.qualification.stop import verify_stop_continuation
    from alexdoor_xas.qualification.visibility import measure_visibility
    from alexdoor_xas.recording.b1_runtime import array

    q = array(env.robot.data.joint_pos)[0, env.arm_ids]
    limits = array(env.limits)[0]
    soft_limits = array(env.robot.data.soft_joint_pos_limits)[0, env.arm_ids]
    contacts = env.contacts.read()
    visibility = measure_visibility(env, door, 0.0, setup.contact_fraction, setup.contact_height)
    position, quaternion = [array(v)[0] for v in env.tool_pose()]
    audit = dict(
        joint_names=[env.robot.joint_names[i] for i in env.arm_ids],
        measured_q=q.tolist(),
        runtime_limits=limits.tolist(),
        runtime_soft_limits=soft_limits.tolist(),
        joint_limit_numerical_policy="one_outward_float32_bound_step_for_hard_and_soft_reset_limits",
        minimum_joint_margin_rad=float(np.minimum(q - limits[:, 0], limits[:, 1] - q).min()),
        minimum_soft_joint_margin_rad=float(
            np.minimum(q - soft_limits[:, 0], soft_limits[:, 1] - q).min()
        ),
        tool_position=position.tolist(),
        tool_quaternion=quaternion.tolist(),
        clearance_lower_bound_m=DoorClearance(env).measure(door, 0.0),
        contacts=contacts,
        visibility=visibility,
        scope="Parked reset only; no continuous posture range or loaded stop qualification",
    )
    audit["passed"] = bool(
        np.isfinite(q).all()
        and within_float32_joint_limits(q, limits)
        and within_float32_joint_limits(q, soft_limits)
        and not contacts["forbidden"]
        and not contacts["contacts"]
        and visibility["passed"]
    )
    write_json(output / "initial-state.json", audit)
    Image.fromarray(array(env.capture.sample.rgb)[0]).save(output / "initial-rgb.png")
    if not audit["passed"]:
        raise ValueError("unsupported_initial_state")
    stopping = verify_stop_continuation(
        env, output / "initial-stop.npz", force_limit_n=setup.force_limit_n
    )
    diagnostic_s = getattr(env.cfg, "stop_diagnostic_continuation_s", 0.0)
    if diagnostic_s:
        stopping["two_second_gate_passed"] = stopping["passed"]
        stopping["diagnostic_continuation"] = verify_stop_continuation(
            env,
            output / "initial-stop-diagnostic.npz",
            duration_s=diagnostic_s,
            force_limit_n=setup.force_limit_n,
        )
        stopping["passed"] &= stopping["diagnostic_continuation"]["passed"]
    write_json(output / "initial-stop.json", stopping)
    if not stopping["passed"]:
        raise ValueError("initial_stop_failed")
    # run_probe resets the complete configured state and ordinary impedance.
    # This detached diagnostic stop never enters the recorded teacher history.


def main(argv=None):
    with ExitStack() as runtime:
        return run_pilot(argv, runtime)


def run_pilot(argv, runtime):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("collect", "qualify", "replay", "rollout", "demonstrate", "reference-trial"),
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument(
        "--urdf-cache-dir", type=Path, help="Private robot/pedestal USD conversion cache"
    )
    parser.add_argument(
        "--setup", type=Path, help="Explicit prospective pilot setup; defaults to corpus setup"
    )
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--condition", help="One condition explicitly declared by the protocol")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--screen-initial-state",
        action="store_true",
        help="Audit the parked reset and its unloaded stop before a nominal collection",
    )
    parser.add_argument(
        "--intermediate-state",
        type=Path,
        help="Qualified source state; collection or separate temporal ACT phase diagnostic",
    )
    parser.add_argument(
        "--interrupt-after-commands",
        type=int,
        help="Controlled collection interruption after a real dispatch, before post-state",
    )
    parser.add_argument(
        "--guarded-teacher",
        action="store_true",
        help="Admit each complete teacher command through the observed A1 runtime",
    )
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--space", choices=("A1_joint_delta", "A2_ee_delta"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--full-a1-act",
        action="store_true",
        help="One ACT checkpoint, with measured feedback on every tick",
    )
    parser.add_argument(
        "--limit-a1-setpoints",
        action="store_true",
        help="Keep full-task ACT requests inside the calibrated planning range",
    )
    parser.add_argument(
        "--diagnostic-hold-s",
        type=float,
        help="Extend only the independent reference hold; retain the setup's push planning horizon",
    )
    parser.add_argument(
        "--diagnostic-goal-deg",
        type=float,
        help="Start the reference hold at this supported opening and release after a stable window",
    )
    parser.add_argument(
        "--temporal-act", action="store_true", help="Native causal temporal ACT A1 checkpoint"
    )
    parser.add_argument(
        "--push-checkpoint",
        type=Path,
        help="Use a second learned A1 checkpoint after 0.30 s of observed contact",
    )
    approach = parser.add_mutually_exclusive_group()
    approach.add_argument(
        "--joint-approach-checkpoint",
        type=Path,
        help="Use a fitted joint approach until the sustained observed contact switch",
    )
    approach.add_argument(
        "--observed-ik-approach",
        action="store_true",
        help="Use guarded sensor-guided IK for acquisition before the learned push",
    )
    parser.add_argument(
        "--joint-push-checkpoint",
        type=Path,
        help="Use a sensor-conditioned joint velocity field at the contact switch",
    )
    parser.add_argument(
        "--calibrated-push-posture",
        action="store_true",
        help="Use redundant arm motion to keep a learned push within its loaded calibration",
    )
    parser.add_argument("--late-push-checkpoint", type=Path, action="append", default=[])
    parser.add_argument(
        "--align-learned-tool",
        nargs="?",
        const="approach",
        choices=("approach", "contact", "hold"),
        help="Start alignment during approach, confirmed contact, or the observed opening hold",
    )
    parser.add_argument(
        "--late-push-turn-deg",
        type=float,
        action="append",
        default=[],
        help="Observed panel rotation since contact for the late learned push",
    )
    parser.add_argument(
        "--diagnostic-release-turn-deg",
        type=float,
        help="Probe learned withdrawal from an observed loaded turn before hold. "
        "Excluded from full-task evaluation and demonstration intake.",
    )
    parser.add_argument(
        "--release-checkpoint",
        type=Path,
        help="Learned joint withdrawal after a sensor-confirmed held opening",
    )
    parser.add_argument(
        "--reference-recording",
        type=Path,
        help="Diagnostic A1 command replay through the same operational checks; no learned success",
    )
    parser.add_argument(
        "--reference-prefix-recording",
        type=Path,
        help="Diagnostic observed prefix followed by temporal ACT; never full learned success",
    )
    parser.add_argument(
        "--reference-prefix-commands",
        type=int,
        help="Positive multiple of six staging commands, followed permanently by ACT",
    )
    takeover_trigger = parser.add_mutually_exclusive_group()
    takeover_trigger.add_argument(
        "--teacher-after-contact-s",
        type=float,
        help="Hand control from ACT to the sensor teacher after sustained observed contact",
    )
    takeover_trigger.add_argument(
        "--teacher-at-turn-deg",
        type=float,
        help="At observed panel rotation under load, hand the learned push to the sensor teacher. "
        "With a release checkpoint, the learner withdraws after a sensor-confirmed hold.",
    )
    takeover_trigger.add_argument(
        "--teacher-at-approach-gap-m",
        type=float,
        help="Hand over when both observed fingertip gaps fit within this precontact distance",
    )
    parser.add_argument(
        "--rollout-compression",
        choices=("none", "lzf", "gzip"),
        default="none",
        help="Optional lossless RGB-D compression for retained rollout evidence",
    )
    parser.add_argument(
        "--cache-temporal-frames",
        action="store_true",
        help="Retain already CUDA-preprocessed capture frames for metadata-only preparation",
    )
    parser.add_argument(
        "--collection-compression",
        choices=("none", "lzf", "gzip"),
        default="none",
        help="Optional lossless RGB-D compression for new teacher recordings",
    )
    parser.add_argument(
        "--operational-recipe",
        type=Path,
        help="Measured observed perception/load/motion recipe for real rollout",
    )
    parser.add_argument("--family", choices=("act", "diffusion"))
    parser.add_argument(
        "--expert-reference",
        type=Path,
        help="Frozen matched reference JSON, read only by independent rollout scoring",
    )
    parser.add_argument(
        "--recipe",
        choices=("rgbd-grid-v1", "rgbd-grid-fixed-units-v2", "rgbd-conv-v1"),
        help="Historical recipe identity; must agree with the protocol and checkpoint",
    )
    args = parser.parse_args(argv)
    if args.diagnostic_hold_s is not None and args.mode != "reference-trial":
        parser.error("--diagnostic-hold-s requires reference-trial")
    if args.diagnostic_goal_deg is not None and args.diagnostic_hold_s is None:
        parser.error("--diagnostic-goal-deg requires --diagnostic-hold-s")
    if args.mode in ("demonstrate", "reference-trial"):
        if not args.operational_recipe or any(
            (
                args.checkpoint,
                args.reference_recording,
                args.reference_prefix_recording,
                args.intermediate_state,
                args.guarded_teacher,
                args.temporal_act,
                args.family,
            )
        ):
            parser.error(
                "Sensor-only demonstration requires normal startup and an operational recipe"
            )
    if args.cache_temporal_frames and args.mode != "collect":
        parser.error("Temporal frame caching requires teacher collection")
    if args.guarded_teacher and (
        args.mode != "collect" or args.operational_recipe is None or args.intermediate_state
    ):
        parser.error("Guarded teacher requires normal-start collection and an operational recipe")
    if args.temporal_act and (
        args.mode != "rollout" or args.family != "act" or args.reference_recording
    ):
        parser.error("Temporal ACT requires learned ACT rollout without reference replay")
    if (args.reference_prefix_recording is None) != (args.reference_prefix_commands is None):
        parser.error("Reference prefix requires both recording and command count")
    if args.reference_prefix_recording is not None and (
        not args.temporal_act
        or args.expert_reference is None
        or args.reference_recording
        or args.intermediate_state
        or args.reference_prefix_commands <= 0
        or args.reference_prefix_commands % 6
    ):
        parser.error("Reference prefix requires normal temporal ACT and six-row boundaries")
    if args.rollout_compression != "none" and args.mode not in ("rollout", "demonstrate"):
        parser.error("Rollout compression is only available for rollout evidence")
    if args.collection_compression != "none" and args.mode != "collect":
        parser.error("Collection compression is only available for teacher collection")
    if args.screen_initial_state and (args.mode != "collect" or args.intermediate_state):
        parser.error("Initial screening requires closed-door collection")
    if args.reference_recording is not None and (args.mode != "rollout" or args.family != "act"):
        parser.error("Reference diagnostic requires rollout with the fixed ACT A1 checkpoint")
    if args.intermediate_state and not (args.mode == "collect" or args.temporal_act):
        parser.error("Intermediate start requires collection or temporal ACT phase diagnostic")
    if args.interrupt_after_commands is not None and args.mode != "collect":
        parser.error("Interruption is collection-only")
    if args.interrupt_after_commands is not None and args.interrupt_after_commands < 1:
        parser.error("Interruption command count must be positive")
    protocol = json.loads(args.protocol.read_text())
    from alexdoor_xas.policies.encoding import LEARNED_RECIPE, protocol_recipe

    try:
        args.recipe = protocol_recipe(protocol, args.recipe)
    except ValueError as error:
        parser.error(str(error))
    if args.mode in ("collect", "qualify") and args.recipe != LEARNED_RECIPE:
        parser.error("New pilot collection requires rgbd-conv-v1; grid recipes are historical")
    frozen = "frozen_temporal_a1" in protocol
    if args.limit_a1_setpoints and not args.full_a1_act:
        parser.error("The calibrated setpoint limit requires full-task ACT")
    if args.full_a1_act and (
        not args.temporal_act
        or frozen
        or any(
            x is not None
            for x in (
                args.intermediate_state,
                args.reference_prefix_recording,
                args.teacher_after_contact_s,
                args.teacher_at_turn_deg,
                args.teacher_at_approach_gap_m,
                args.joint_approach_checkpoint,
                args.push_checkpoint,
                args.joint_push_checkpoint,
                args.release_checkpoint,
                args.align_learned_tool,
                args.diagnostic_release_turn_deg,
            )
        )
        or args.calibrated_push_posture
    ):
        parser.error("Full-task ACT requires a single policy and an ordinary unassisted rollout")
    if (args.joint_approach_checkpoint or args.observed_ik_approach) and not (
        args.temporal_act
        and args.mode == "rollout"
        and args.push_checkpoint
        and not frozen
        and not any(
            (args.reference_recording, args.intermediate_state, args.reference_prefix_recording)
        )
        and args.teacher_at_approach_gap_m is None
    ):
        parser.error("Joint approach requires an ordinary start with a learned push")
    if args.observed_ik_approach and (
        protocol.get("a1_development_selection")
        or args.teacher_after_contact_s is not None
        or args.teacher_at_turn_deg is not None
        or args.diagnostic_release_turn_deg is not None
    ):
        parser.error("Observed IK acquisition is an ordinary diagnostic controller")
    if len(args.late_push_checkpoint) != len(args.late_push_turn_deg) or (
        args.late_push_checkpoint and not args.push_checkpoint
    ):
        parser.error("Each late push requires an initial push checkpoint and a paired turn")
    args.push_stages = list(zip(args.late_push_turn_deg, args.late_push_checkpoint, strict=True))
    if any(not 0 < turn < 180 for turn, _ in args.push_stages) or any(
        a >= b for a, b in zip(args.late_push_turn_deg, args.late_push_turn_deg[1:], strict=False)
    ):
        parser.error("Learned push turns must increase between 0 and 180 degrees")
    args.late_push_turn_deg, args.late_push_checkpoint = next(iter(args.push_stages), (None, None))
    if args.joint_push_checkpoint is not None and (
        args.push_checkpoint
        or args.late_push_checkpoint
        or args.teacher_after_contact_s is not None
        or args.teacher_at_turn_deg is not None
        or args.mode != "rollout"
    ):
        parser.error("Joint push requires an ordinary learned contact switch")
    if (args.calibrated_push_posture or args.align_learned_tool) and (
        not (
            args.push_checkpoint
            or args.joint_push_checkpoint
            or (
                args.reference_prefix_recording
                and not frozen
                and args.align_learned_tool in (None, "contact")
            )
        )
        or args.mode != "rollout"
    ):
        parser.error("Joint posture and tool alignment feedback require a learned push rollout")
    if args.align_learned_tool == "hold" and args.release_checkpoint is None:
        parser.error("Hold-phase wrist alignment requires the observed hold and learned withdrawal")
    if args.diagnostic_release_turn_deg is not None and not (
        args.release_checkpoint
        and args.push_checkpoint
        and args.temporal_act
        and not frozen
        and 0 < args.diagnostic_release_turn_deg < 180
        and args.teacher_at_turn_deg is None
        and args.teacher_after_contact_s is None
        and args.teacher_at_approach_gap_m is None
    ):
        parser.error("Diagnostic withdrawal requires an ordinary learned push and observed turn")
    if args.release_checkpoint is not None and (
        args.mode != "rollout"
        or not (
            args.push_checkpoint
            or args.joint_push_checkpoint
            or (args.reference_prefix_recording and not frozen)
        )
        or args.teacher_after_contact_s is not None
        or args.reference_recording
    ):
        parser.error(
            "Learned withdrawal requires ordinary temporal A1 execution and a push checkpoint"
        )
    if (args.push_checkpoint or args.joint_push_checkpoint) and (
        not args.temporal_act
        or args.intermediate_state
        or args.reference_prefix_recording
        or args.teacher_at_approach_gap_m is not None
        or frozen
        or protocol.get("a1_development_selection")
    ):
        parser.error(
            "Learned contact switching requires an ordinary, unfrozen temporal ACT rollout"
        )
    declared = (
        protocol.get("evaluation_panel", protocol.get("episodes", ()))
        if frozen or args.mode in ("rollout", "demonstrate")
        else protocol["episodes"]
    )
    condition = args.condition or protocol.get("condition", "nominal")
    selected = [
        e
        for e in declared
        if e["asset_id"] == args.asset_id
        and e.get("condition", protocol.get("condition", "nominal")) == condition
    ]
    if len(selected) != 1 or (not frozen and selected[0]["split"] not in ("train", "development")):
        parser.error("Select one declared condition. Sealed identities require a frozen A1 panel")
    if (
        args.teacher_after_contact_s is not None
        or args.teacher_at_approach_gap_m is not None
        or args.teacher_at_turn_deg is not None
    ) and (
        args.mode != "rollout"
        or not args.temporal_act
        or args.expert_reference is None
        or args.reference_recording
        or args.reference_prefix_recording
        or args.intermediate_state
        or frozen
        or selected[0]["split"] != "train"
        or (args.teacher_at_turn_deg is not None and not 0 < args.teacher_at_turn_deg < 180)
        or (
            args.teacher_after_contact_s is not None
            and not 0 <= args.teacher_after_contact_s < math.inf
        )
        or (
            args.teacher_at_approach_gap_m is not None
            and not 0 < args.teacher_at_approach_gap_m < math.inf
        )
    ):
        parser.error(
            "Teacher takeover requires train-split ACT with a valid contact time, turn or gap"
        )
    if args.mode == "replay" and (args.recording is None or args.space is None):
        parser.error("Replay needs a recording and action space")
    if args.mode == "rollout" and (
        args.checkpoint is None
        and args.reference_recording is None
        or args.family is None
        or args.operational_recipe is None
    ):
        parser.error(
            "Rollout requires a declared train/development condition, checkpoint family "
            "and operational recipe"
        )
    campaign = selected[0].get("collection_case")
    if campaign is not None and (
        args.mode != "collect" or campaign.get("family") not in ("A", "B", "C", "D")
    ):
        parser.error("A short campaign cell requires collect and family A/B/C/D")
    if (
        campaign is not None
        and campaign.get("record_inspection_history", False)
        and (campaign["family"] != "A" or args.intermediate_state is not None)
    ):
        parser.error("Common inspection history requires a normal-start A collection")
    lighting_scale = float(selected[0].get("lighting_scale", 1.0))
    if not math.isfinite(lighting_scale) or lighting_scale <= 0:
        parser.error("Declared simulated lighting scale must be finite and positive")
    from alexdoor_xas.qualification.corpus import load_corpus

    corpus = load_corpus(REPO / "datasets/doors/b1/corpus.json", REPO)
    entry = next(e for e in corpus["doors"] if e["asset_id"] == args.asset_id)
    if entry["split"] != selected[0]["split"]:
        raise ValueError("Pilot identity differs from frozen corpus split")
    if frozen:
        from alexdoor_xas.qualification.a1_panel import validate_panel, verify_frozen_run

        validate_panel(declared, corpus["doors"])
        verify_frozen_run(
            protocol, args, os.environ.get("ISAAC_PHYSICS_PROFILE", "isaacsim_physx"), REPO
        )
    args.output.mkdir(parents=True, exist_ok=False)
    if frozen:
        write_json(
            args.output / "frozen-case.json",
            dict(mode=args.mode, case=selected[0], freeze=protocol["frozen_temporal_a1"]),
        )
    elif (
        protocol.get("a1_development_selection") is True
        and args.temporal_act
        and entry["split"] == "development"
        and args.expert_reference
        and not (args.intermediate_state or args.reference_prefix_recording)
    ):
        from alexdoor_xas.qualification.a1_panel import development_settings
        from alexdoor_xas.qualification.contracts import sha256_file

        settings = development_settings(
            protocol,
            args.setup or REPO / corpus["setup"]["path"],
            args.operational_recipe,
            os.environ.get("ISAAC_PHYSICS_PROFILE", "isaacsim_physx"),
            REPO,
        )
        write_json(
            args.output / "development-case.json",
            dict(
                case=selected[0], checkpoint_sha256=sha256_file(args.checkpoint), settings=settings
            ),
        )
    folder = args.asset_root / args.asset_id
    for name in ("prepared.json", "recipe.json", "candidate.json"):
        if (folder / name).read_bytes() != (
            REPO / "datasets/doors/b1" / args.asset_id / name
        ).read_bytes():
            raise ValueError(f"Different prepared input: {name}")
    from alexdoor_xas.qualification.b1_runtime import NATIVE_STEEL_PROFILE, native_selected

    native = native_selected()
    if native and os.environ["ISAAC_PHYSICS_PROFILE"] != NATIVE_STEEL_PROFILE:
        parser.error("RGB-D policy pilots require the native OVRTX camera for Steel")
    if not native:
        from isaaclab.app import AppLauncher

        options = dict(headless=True, enable_cameras=True, device="cuda:0", width=1280, height=720)
        if kit_root := os.environ.get("ISAAC_SHARED_KIT_ROOT"):
            options["kit_args"] = f"--portable-root {kit_root}"
        app = AppLauncher(**options).app
        runtime.callback(app.close)
    import torch

    from alexdoor_xas.assets.identity import RobotAssetRef
    from alexdoor_xas.perception.inspection import acquisition_inspection, load_inspection
    from alexdoor_xas.qualification.door_geometry import PreparedDoor
    from alexdoor_xas.qualification.expert import configure_physics_substeps, probe_config
    from alexdoor_xas.qualification.synthetic_probe import ProbeSetup, run_probe
    from alexdoor_xas.recording.b1_runtime import array, camera_calibration
    from alexdoor_xas.recording.teacher import TemporalExpertRecorder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    inspection = load_inspection(REPO / "configs/perception_inspection.json")
    if args.operational_recipe is not None:
        inspection = acquisition_inspection(
            inspection,
            json.loads(args.operational_recipe.read_text()).get("inspection_acquisition"),
        )
    setup_path = args.setup or REPO / corpus["setup"]["path"]
    setup_values = json.loads(setup_path.read_text())
    for field in ("door_mass_scale", "door_hinge_damping"):
        if field in selected[0]:
            setup_values[field] = selected[0][field]
    setup = ProbeSetup(**setup_values)
    setup.neck = tuple(inspection["waypoints"][-1][1:])
    door = PreparedDoor(
        folder,
        json.loads((folder / "prepared.json").read_text()),
        json.loads((folder / "recipe.json").read_text()),
        translation_xy_m=selected[0].get("door_translation_xy_m", (0.0, 0.0)),
    )
    cfg = probe_config(door, setup, "cuda:0")
    # OVRTX imports scene lights when the renderer starts.
    base_intensity = cfg.dome_light_intensity
    cfg.dome_light_intensity = base_intensity * lighting_scale
    cfg.observed_load_feedback = True
    cfg.recover_force_only_gap = True
    cfg.measure_surface_components = True
    if args.urdf_cache_dir is not None:
        cfg.urdf_cache_dir = str(args.urdf_cache_dir.expanduser().resolve())
    cfg.seed = selected[0]["seed"]
    cfg.camera_mount_pitch_rad = inspection["mount_pitch_rad"]
    stop_diagnostic_s = 0.0
    if args.operational_recipe is not None:
        recipe = json.loads(args.operational_recipe.read_text())
        cfg.stop_stiffness = tuple(recipe.get("stop_stiffness", cfg.stop_stiffness))
        margin = recipe.get("pose_target_margin_rad")
        cfg.pose_target_margin_rad = None if margin is None else tuple(margin)
        domain = recipe.get("pose_target_domain_rad")
        cfg.pose_target_domain_rad = None if domain is None else tuple(map(tuple, domain))
        centering = recipe.get("pose_centering_domain_rad")
        cfg.pose_centering_domain_rad = None if centering is None else tuple(map(tuple, centering))
        posture_support = recipe.get("pose_posture_support_rad")
        cfg.pose_posture_support_rad = (
            None if posture_support is None else tuple(map(tuple, posture_support))
        )
        stopping_reserve = recipe.get("pose_posture_stopping_reserve_rad")
        cfg.pose_posture_stopping_reserve_rad = (
            None if stopping_reserve is None else tuple(stopping_reserve)
        )
        cfg.pose_feedback_time_constant_s = recipe.get("pose_feedback_time_constant_s")
        cfg.pose_reference_feedforward = recipe.get("pose_reference_feedforward", False)
        cfg.pose_normal_compliance = recipe.get("pose_normal_compliance", False)
        cfg.pose_normal_transport = recipe.get("pose_normal_transport", False)
        cfg.pose_finite_tangent_impedance = recipe.get("pose_finite_tangent_impedance", False)
        cfg.pose_tool_frame_reference = cfg.pose_finite_tangent_impedance
        configure_physics_substeps(cfg, recipe.get("physics_substeps", cfg.decimation))
        stop_diagnostic_s = float(recipe.get("stop_diagnostic_continuation_s", 0.0))
        if not math.isfinite(stop_diagnostic_s) or stop_diagnostic_s < 0:
            raise ValueError("Invalid stop diagnostic duration")
        cfg.stop_diagnostic_continuation_s = stop_diagnostic_s
    if native:
        from isaaclab_ov.renderers import OVRTXRendererCfg

        from alexdoor_xas.qualification.b1_runtime import launch_native_steel

        cfg.native_renderer_cfg = OVRTXRendererCfg(
            log_file_path=str((args.output / "ovrtx.log").resolve()), log_level="info"
        )
        runtime.enter_context(launch_native_steel(cfg))
    from alexdoor_xas.envs.door_task.door_push_purdue_env import DoorPushPurdueEnv

    env = DoorPushPurdueEnv(cfg)
    runtime.callback(env.close)
    env.reset()  # Establish the configured robot state before any fallible setup.
    budget = (
        selected[0].get("collection_budget", protocol.get("collection_budget", {}))
        if args.mode in ("collect", "qualify")
        else {}
    )
    sim_guard = budget.get("sim_s_per_case")
    restore_interruption = install_interruption(
        env,
        max_wall_s=budget.get("wall_s_per_case"),
        max_sim_s=None if sim_guard is None else sim_guard - 2.0 - stop_diagnostic_s,
    )
    write_json(
        args.output / "physical-case-start.json",
        dict(mode=args.mode, condition=condition, wall_time=time()),
    )
    robot = RobotAssetRef(
        "purdue_alex003_full_convex_wsg32_umi_v1",
        hashlib.sha256(env.robot_urdf_path.read_bytes()).hexdigest(),
    )
    write_json(
        args.output / "runtime.json",
        dict(
            robot_asset=robot.to_dict(),
            urdf=str(env.robot_urdf_path),
            device=torch.cuda.get_device_name(),
            physics_profile=os.environ.get("ISAAC_PHYSICS_PROFILE", "isaacsim_physx"),
            geometry_clock=(
                recipe.get("geometry_clock", "synchronous_simulation")
                if args.operational_recipe is not None
                else None
            ),
            setup=setup.to_dict(),
            setup_path=str(setup_path.resolve()),
            condition=condition,
            seed=cfg.seed,
            **(
                {"door_translation_xy_m": door.translation_m[:2].tolist()}
                if door.translation_m.any()
                else {}
            ),
            evaluation_tier=selected[0].get("tier"),
            stop_stiffness=list(cfg.stop_stiffness),
            pose_target_margin_rad=cfg.pose_target_margin_rad,
            pose_target_domain_rad=cfg.pose_target_domain_rad,
            pose_centering_domain_rad=cfg.pose_centering_domain_rad,
            pose_posture_support_rad=cfg.pose_posture_support_rad,
            pose_posture_stopping_reserve_rad=cfg.pose_posture_stopping_reserve_rad,
            pose_feedback_time_constant_s=cfg.pose_feedback_time_constant_s,
            pose_reference_feedforward=cfg.pose_reference_feedforward,
            pose_normal_compliance=cfg.pose_normal_compliance,
            pose_normal_transport=cfg.pose_normal_transport,
            pose_finite_tangent_impedance=cfg.pose_finite_tangent_impedance,
            physical_joint_limits_rad=array(env.limits)[0].tolist(),
            pose_target_limits_rad=array(env.pose_limits)[0].tolist(),
            physics_dt=cfg.sim.dt,
            control_dt=env.step_dt,
            physics_substeps=cfg.decimation,
            render_interval=cfg.sim.render_interval,
            lighting=dict(
                scope="simulated_dome_light",
                scale=lighting_scale,
                base_intensity=base_intensity,
                intensity=cfg.dome_light_intensity,
            ),
        ),
    )
    from alexdoor_xas.qualification.collection_dynamics import active_door_dynamics

    write_json(
        args.output / "active-dynamics.json",
        dict(
            active=active_door_dynamics(env),
            authored=getattr(env, "door_dynamics_override", None),
        ),
    )
    started = perf_counter()
    stop_attempted = False
    recorder = None
    try:
        if args.mode in ("collect", "qualify", "reference-trial"):
            # These geometric checks supplement every-row physical contact checks.
            import numpy as np

            from alexdoor_xas.envs.door_task.door_push_purdue_env import PEDESTAL

            intersections = door.pedestal_intersections(env.sim.stage, PEDESTAL)
            contact, rotation = door.contact_pose(0.0, setup.contact_fraction, setup.contact_height)
            faces = [face @ rotation.T + contact for face in env.push_geometry.distal_faces]
            support = door.footprint_inside(np.concatenate(faces), 0.0)
            obstructions = door.footprint_obstructions(
                faces, setup.position_tolerance, rotation[:, 0]
            )
            write_json(
                args.output / "geometry-support.json",
                dict(
                    pedestal_intersections=intersections,
                    footprint_inside=bool(support),
                    footprint_obstructions=obstructions,
                ),
            )
            if intersections or not support or obstructions:
                raise ValueError("unsupported_prescribed_contact_geometry")
        if args.screen_initial_state:
            screen_initial_state(env, door, setup, args.output)
        if args.mode in ("qualify", "reference-trial"):
            # One current-setup applicability check of a prospectively fixed
            # requirement. This does not publish a new maximum-opening reference
            # or produce expert supervision; corpus reference pairing is unchanged.
            result = run_probe(
                env,
                door,
                setup,
                args.output / "teacher",
                capture_evidence=False,
                inspection=inspection,
                diagnostic_hold_s=args.diagnostic_hold_s,
                diagnostic_goal_deg=args.diagnostic_goal_deg,
            )
            if args.mode == "reference-trial":
                scope = (
                    "extended_hold_reference_diagnostic"
                    if args.diagnostic_hold_s is not None
                    else "independent_scoring_reference_trial"
                )
                result.update(scope=scope, asset_id=args.asset_id)
            else:
                required = protocol["collection_required_opening_deg"][args.asset_id]
                result.update(
                    required_opening_deg=required,
                    opening_requirement_passed=bool(
                        result["angle_deg"] is not None and result["angle_deg"] >= required
                    ),
                    scope="fixed_requirement_current_setup_applicability",
                    expert_supervision=False,
                    publishes_expert_reference=False,
                )
                result["passed"] = bool(result["passed"] and result["opening_requirement_passed"])
        elif args.mode == "collect":
            metadata = dict(
                entry,
                episode_id=selected[0].get("episode_id", f"{args.asset_id}-{condition}-pilot"),
                condition=condition,
                lighting_scale=lighting_scale,
                seed=cfg.seed,
                setup=setup.to_dict(),
                teacher="frozen_arm_expert_with_inspection",
                full_cycle_correction=selected[0].get("full_cycle_correction"),
                inspection=inspection,
                robot_asset=robot.to_dict(),
            )
            if campaign is not None:
                from alexdoor_xas.qualification.collection_phase import collection_supervised_phases

                required_phases = {
                    "A": ["approach", "contact"],
                    "B": ["approach", "contact", "push"],
                    "C": ["push", "hold", "release", "stabilize"],
                    "D": ["hold", "release", "stabilize"],
                }[campaign["family"]]
                metadata.update(
                    subtask=dict(
                        name=campaign["family"],
                        required_phases=required_phases,
                        supervised_phases=collection_supervised_phases(campaign["family"]),
                    ),
                    collection_case=campaign,
                    static_reference_time_s=(
                        float(inspection["waypoints"][-1][0])
                        if campaign.get("record_inspection_history", False)
                        else 0.0
                    ),
                    action_roles={"expert": 0, "injected_excluded": 1, "corrective": 2},
                )
                if campaign["family"] in ("C", "D") and args.intermediate_state is None:
                    raise ValueError(
                        "Late short phases require a qualified actual-condition source"
                    )
            intermediate = None
            if args.intermediate_state is not None:
                import numpy as np

                intermediate = dict(np.load(args.intermediate_state, allow_pickle=False))
                origin = json.loads(str(intermediate["metadata"]))
                source_result = json.loads(
                    Path(
                        origin.get("source_result", args.intermediate_state.parent / "result.json")
                    ).read_text()
                )
                origin_setup = ProbeSetup(**origin["setup"]).to_dict()
                actual_setup = setup.to_dict()
                timing_fields = {
                    "approach_s",
                    "contact_s",
                    "release_s",
                    "preroll_s",
                    "horizon_s",
                    "intermediate_preroll_s",
                }
                if campaign is None:
                    timing_fields = set()
                same_condition = all(
                    json.loads(json.dumps(value)) == json.loads(json.dumps(actual_setup[key]))
                    for key, value in origin_setup.items()
                    if key not in timing_fields
                )
                expected_phase = (
                    "push" if campaign is not None and campaign["family"] in ("C", "D") else "hold"
                )
                if (
                    str(intermediate.get("phase", "hold")) != expected_phase
                    or origin["asset_id"] != args.asset_id
                    or origin["split"] != entry["split"]
                    or not same_condition
                    or not source_result["passed"]
                    or not source_result["released"]
                    or not source_result["stabilized"]
                ):
                    raise ValueError(
                        "Intermediate start requires a qualified same-group source/setup"
                    )
                metadata.update(
                    intermediate_start=True,
                    source_episode_id=origin["episode_id"],
                    source_state=str(args.intermediate_state.resolve()),
                    episode_id=metadata["episode_id"] + "-intermediate",
                )
            elif args.interrupt_after_commands is not None:
                metadata["episode_id"] += "-interrupted"
            # Distinct attempts can later coexist in one train normalization set.
            # Keep source linkage separately; never rename original recordings.
            from uuid import uuid4

            metadata["episode_family_id"] = metadata["episode_id"]
            metadata["episode_id"] += ":" + str(uuid4())
            task_hold = None
            if selected[0].get("completion_hold_max_s") is not None:
                if campaign is not None or intermediate is not None:
                    raise ValueError("Task-goal hold requires complete collection")
                task_hold = dict(
                    required_opening_deg=protocol["collection_required_opening_deg"][args.asset_id],
                    minimum_s=setup.hold_settle_s,
                    maximum_s=float(selected[0]["completion_hold_max_s"]),
                    handoff_at_required_opening=bool(
                        selected[0].get("completion_opening_handoff", False)
                    ),
                )
                metadata["task_hold_completion"] = task_hold
            recorder_type, recorder_options = TemporalExpertRecorder, {}
            if args.guarded_teacher:
                from alexdoor_xas.recording.guarded_teacher import GuardedTeacherRecorder

                recorder_type = GuardedTeacherRecorder
                recorder_options = dict(
                    operational_recipe=args.operational_recipe, robot_asset=robot
                )
            recorder = recorder_type(
                args.output / "episode.hdf5",
                metadata,
                **recorder_options,
                interrupt_after_commands=args.interrupt_after_commands,
                cache_temporal_frames=args.cache_temporal_frames,
                image_compression=(
                    None if args.collection_compression == "none" else args.collection_compression
                ),
            )
            recorder.calibration = camera_calibration(env)
            result = None
            try:
                result = run_probe(
                    env,
                    door,
                    setup,
                    args.output / "teacher",
                    recorder=recorder,
                    capture_evidence=False,
                    inspection=(
                        inspection
                        if campaign is None or campaign.get("record_inspection_history", False)
                        else None
                    ),
                    intermediate=intermediate,
                    campaign=campaign,
                    task_hold=task_hold,
                    controller=recorder.execute if args.guarded_teacher else None,
                    full_cycle_correction=selected[0].get("full_cycle_correction"),
                )
                required = (
                    None
                    if campaign is not None
                    else protocol.get("collection_required_opening_deg", {}).get(args.asset_id)
                )
                if required is not None:
                    from alexdoor_xas.qualification.collection_phase import (
                        qualify_opening_requirement,
                    )

                    result = qualify_opening_requirement(result, required)
                # One finalization owner, after the ordinary physical tail.
                # Safety-stop verification happens after detaching the recorder.
                recorder.finish(result)
                result.update(
                    task_success=bool(result["passed"] and campaign is None),
                    recording_complete=True,
                )
            except (Exception, KeyboardInterrupt) as error:
                termination = collection_termination_reason(error)
                result = dict(
                    passed=False,
                    task_success=False,
                    recording_complete=False,
                    stop_reason=termination,
                    termination=termination,
                    error=repr(error),
                    task_failure_before_exception=getattr(error, "probe_task_failure", None),
                    exception_phase=getattr(error, "probe_exception_phase", None),
                    traceback=traceback.format_exc(),
                )
                recorder.interrupt(result)
            finally:
                # Detach/flush the producer before stopping; model teardown can wait.
                recorder.close_recording()
            result["online_checks"] = recorder.online_checks
        elif args.mode == "replay":
            result = replay(env, args, protocol)
        else:
            result = rollout(env, args, protocol, robot, setup, inspection, entry["split"])
        restore_interruption()
        if not stop_attempted:
            from alexdoor_xas.qualification.stop import verify_stop_continuation

            stop_attempted = True
            result["post_stop"] = verify_stop_continuation(
                env, args.output / "post-stop.npz", force_limit_n=setup.force_limit_n
            )
            if not result["post_stop"]["passed"]:
                result["passed"] = False
        if stop_diagnostic_s:
            result["post_stop_diagnostic"] = verify_stop_continuation(
                env,
                args.output / "post-stop-diagnostic.npz",
                duration_s=stop_diagnostic_s,
                force_limit_n=setup.force_limit_n,
            )
        result["safety_stop_passed"] = bool(
            result["post_stop"]["passed"]
            and result.get("post_stop_diagnostic", {"passed": True})["passed"]
        )
        if args.mode in ("demonstrate", "reference-trial") or frozen:
            from alexdoor_xas.qualification.stop import a1_stop_windows_passed

            result["safety_stop_passed"] = a1_stop_windows_passed(result)
        if args.temporal_act or args.mode in ("demonstrate", "reference-trial"):
            result["passed"] = bool(result["passed"] and result["safety_stop_passed"])
            if "intermediate_phase_success" in result:
                result["intermediate_phase_success"] &= result["safety_stop_passed"]
        if (
            args.temporal_act
            and result.get("full_task_eligible")
            and result.get("physical_evaluation")
        ):
            from alexdoor_xas.qualification.pilot_evaluation import autonomous_opening_result

            result["autonomous_opening"] = autonomous_opening_result(result)
            if result.get("release_coast_time_s") is not None:
                from alexdoor_xas.qualification.pilot_evaluation import coasting_finish_result

                with (args.output / "evaluator-control-state.jsonl").open() as stream:
                    result["coasting_finish"] = coasting_finish_result(
                        result, map(json.loads, stream), setup, env.step_dt
                    )
        if args.mode == "demonstrate":
            result["demonstration_qualified"] = bool(
                result["passed"] and result["recording_complete"]
            )
        if args.mode == "collect":
            from alexdoor_xas.recording.quality import review_native_collection

            path = args.output / "episode.hdf5"
            result["recording_validation"] = (
                review_native_collection(path)
                if path.exists()
                else dict(
                    integrity_passed=False,
                    complete=False,
                    data_usable=False,
                    reason="recording_not_started",
                )
            )
            result["data_usable"] = result["recording_validation"]["data_usable"]
            result["full_task_success"] = result["recording_validation"].get(
                "full_task_success", False
            )
            result["demonstration_qualified"] = bool(
                (
                    result.get("subtask_success", False)
                    if campaign is not None
                    else result["task_success"]
                )
                and result["recording_validation"].get("required_scope_coverage", False)
            )
            result["passed"] = bool(
                result["demonstration_qualified"] and result["safety_stop_passed"]
            )

        result["accounted_simulation_s"] = (
            env.collection_physics_s
            + result["post_stop"]["duration_s"]
            + result.get("post_stop_diagnostic", {}).get("duration_s", 0.0)
        )
        if native:
            from alexdoor_xas.qualification.b1_runtime import native_state

            result["native_runtime"] = native_state(env, stepped=True)
        result["wall_s"] = perf_counter() - started
        write_json(args.output / "report.json", result)
        print(json.dumps(result), flush=True)
    except Exception as error:
        write_json(
            args.output / "failure.json",
            dict(
                error=repr(error), traceback=traceback.format_exc(), wall_s=perf_counter() - started
            ),
        )
        raise
    finally:
        restore_interruption()
        if not stop_attempted:
            from alexdoor_xas.qualification.stop import verify_stop_continuation

            try:
                stopping = verify_stop_continuation(
                    env, args.output / "interrupted-stop.npz", force_limit_n=setup.force_limit_n
                )
                write_json(args.output / "interrupted-stop.json", stopping)
            except Exception as stop_error:
                write_json(args.output / "stop-failure.json", dict(error=repr(stop_error)))
        if recorder is not None:
            recorder.close()
    from alexdoor_xas.qualification.pilot_evaluation import pilot_task_passed

    return 0 if pilot_task_passed(result) else 1


def replay(env, args, protocol):
    """Diagnostic replays stop before loaded contact; source labels use measured state."""
    import h5py
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    from alexdoor_xas.action.b1 import apply_pose_delta, robot_actions
    from alexdoor_xas.action.frames import ObjectFrame
    from alexdoor_xas.policies.purdue import PurdueFK, contact_status
    from alexdoor_xas.recording.b1 import PHASES
    from alexdoor_xas.recording.b1_runtime import array

    env.reset()
    fk = PurdueFK(env.robot_urdf_path)
    costs, rows = [], []
    failure = None
    with h5py.File(args.recording) as source:
        calibration = json.loads(source["metadata"].attrs["calibration"])
        obs, commands = source["observations"], source["commands"]
        start = next(i for i, p in enumerate(commands["phase"][:]) if PHASES[int(p)] != "inspect")
        end = min(start + protocol["replay_approach_ticks"], len(commands["time_s"]))
        for tick in range(end):
            begin = perf_counter()
            q = array(env.capture.sample.joint_position)[0]
            tool = fk(q, calibration)
            original = fk(obs["joint_position"][tick], calibration)
            goal = ObjectFrame(commands["tool_position"][tick], commands["tool_rotation"][tick])
            labels = robot_actions(
                obs["joint_position"][tick, :7], commands["joint_target"][tick], original, goal
            )
            env.set_neck_target(commands["neck_target"][tick])
            if args.space == "A1_joint_delta":
                env.step_a1(labels[args.space])
            else:
                predicted = apply_pose_delta(tool, labels[args.space])
                env.command_pose(predicted.origin, Rotation.from_matrix(predicted.rot).as_quat())
                env.step(torch.zeros((1, 6), device=env.device))
            observed = fk(array(env.capture.sample.joint_position)[0], calibration)
            expected = fk(obs["joint_position"][tick + 1], calibration)
            reason, force, gap = contact_status(env.contact_history, 80)
            rows.append(
                [
                    tick,
                    np.max(
                        np.abs(
                            array(env.capture.sample.joint_position)[0, :7]
                            - obs["joint_position"][tick + 1, :7]
                        )
                    ),
                    np.linalg.norm(observed.origin - expected.origin),
                    Rotation.from_matrix(observed.rot @ expected.rot.T).magnitude(),
                    force,
                    float("nan") if gap is None else gap,
                ]
            )
            costs.append((perf_counter() - begin) * 1000)
            if reason or force > 0:
                failure = reason or "unexpected_loaded_replay"
                break
    values = np.asarray(rows)
    np.savez_compressed(args.output / "trace.npz", values=values, cycle_ms=costs)
    arm = values[start:] if len(values) > start else values
    passed = (
        failure is None
        and len(values) == end
        and arm[:, 2].max() <= protocol["criteria"]["position_m"]
        and arm[:, 3].max() <= protocol["criteria"]["rotation_rad"]
    )
    env.sim.stage.Export(str(args.output / "scene.usda"))
    return dict(
        passed=bool(passed),
        scope="unloaded_command_replay_including_inspection_and_approach_rotation",
        space=args.space,
        ticks=len(values),
        approach_ticks=max(0, len(values) - start),
        failure=failure,
        max_joint_error_rad=float(arm[:, 1].max()),
        max_tool_position_error_m=float(arm[:, 2].max()),
        max_tool_rotation_error_rad=float(arm[:, 3].max()),
        peak_force_n=float(values[:, 4].max()),
        cycle_p50_ms=float(np.median(costs)),
        cycle_p95_ms=float(np.percentile(costs, 95)),
        cycle_max_ms=max(costs),
        contact_rollout_ready=False,
    )


def rollout(env, args, protocol, robot, setup, inspection, split):
    """Run learned commands with observed geometry and actual-motion admission."""
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    import numpy as np
    import torch
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from alexdoor_xas.perception.evaluation import json_safe
    from alexdoor_xas.policies.b1 import B1Policy
    from alexdoor_xas.policies.encoding import pilot_binding
    from alexdoor_xas.policies.pilot_runtime import observed_pilot_runtime
    from alexdoor_xas.policies.purdue import contact_status
    from alexdoor_xas.policies.rollout import B1Runner, MatchedReplay
    from alexdoor_xas.qualification.pilot_evaluation import PilotEvaluation, physical_row
    from alexdoor_xas.recording.b1 import PHASES
    from alexdoor_xas.recording.b1_runtime import array
    from alexdoor_xas.recording.rollout import RolloutWriter

    binding = pilot_binding(
        inspection,
        depth_interval_m=(env.capture.near_m, env.capture.far_m),
        recipe=args.recipe,
    )
    case = json.loads((args.output / "runtime.json").read_text())
    teacher = args.mode == "demonstrate"
    a1_recipe = (
        json.loads(args.operational_recipe.read_text())
        if (teacher or args.temporal_act) and args.operational_recipe is not None
        else {}
    )
    retained_hold = a1_recipe.get("retained_opening_hold", False)
    count_hold_ramp = a1_recipe.get("count_observed_hold_ramp", False)
    hold_ramp_s = a1_recipe.get("observed_hold_ramp_s", 0.0)
    if type(count_hold_ramp) is not bool or (
        count_hold_ramp and not (retained_hold and hold_ramp_s > 0)
    ):
        raise ValueError("Counting the hold ramp requires retained opening and a positive ramp")
    if type(retained_hold) is not bool or (
        retained_hold and not a1_recipe.get("observed_hold_goal_deg")
    ):
        raise ValueError(
            "Retained opening requires a boolean selection and an observed opening goal"
        )
    takeover_mode = (
        args.teacher_after_contact_s is not None
        or args.teacher_at_approach_gap_m is not None
        or args.teacher_at_turn_deg is not None
    )

    def make_sensor_teacher(binding, io, motion):
        from alexdoor_xas.policies.a1_teacher import SensorA1Teacher

        # Plan within the existing calibrated loaded range, allowing the same
        # one-step motion and stopping travel checked independently at dispatch.
        teacher_recipe = a1_recipe
        teacher_setup = replace(
            setup, release_s=teacher_recipe.get("withdrawal_s", setup.release_s)
        )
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
            resolve_tangent=teacher_recipe.get("resolve_loaded_tangent", False),
            resolve_acquisition_tangent=teacher_recipe.get("resolve_acquisition_tangent", False),
            follow_normal=teacher_recipe.get("follow_loaded_normal", False),
            align_contact_normal=teacher_recipe.get("align_contact_normal", False),
            loaded_wrist_rate_rad_s=teacher_recipe.get("loaded_wrist_rate_rad_s"),
            hold_goal_deg=teacher_recipe.get("observed_hold_goal_deg"),
            retained_opening_hold=retained_hold,
            count_hold_ramp=count_hold_ramp,
            hold_ramp_s=hold_ramp_s,
            push_pace_deg_s=teacher_recipe.get("observed_push_pace_deg_s"),
            limit_pressure_rate=teacher_recipe.get("limit_loaded_pressure_rate", False),
            windowed_pressure_feedback=teacher_recipe.get("windowed_pressure_feedback", False),
            transport_surface_motion=teacher_recipe.get("transport_loaded_surface_motion", False),
            settling_force_n=teacher_recipe.get("estimated_settling_force_n"),
            use_settling_admittance=teacher_recipe.get("use_settling_admittance", False),
            match_settling_normal=teacher_recipe.get("match_settling_normal", False),
            match_push_normal=teacher_recipe.get("match_push_normal", False),
            external_withdrawal=takeover_mode and args.release_checkpoint is not None,
            loaded_position_bounds=motion.loaded_position_bounds()
            if teacher_recipe.get("increment_loaded_setpoint")
            else None,
            anchored_release=teacher_recipe.get("anchored_release", False),
            delivered_arm_target=io.delivered_arm_target,
            trapezoidal_withdrawal=teacher_recipe.get("trapezoidal_withdrawal", False),
            withdrawal_distance_m=teacher_recipe.get("withdrawal_distance_m"),
            reanchor_precontact=args.observed_ik_approach,
        )

    if teacher:
        from alexdoor_xas.action.spaces import A1_JOINT_DELTA

        observer, io, geometry, motion, load_log, contact_log = observed_pilot_runtime(
            env, binding, robot, setup, args.operational_recipe, args.output, A1_JOINT_DELTA
        )
        binding = observer.binding
        policy = make_sensor_teacher(binding, io, motion)
    elif args.temporal_act:
        from alexdoor_xas.action.spaces import A1_JOINT_DELTA
        from alexdoor_xas.policies.act.execution import temporal_a1_runner
        from alexdoor_xas.policies.act.native_temporal import NativeTemporalEvents
        from alexdoor_xas.policies.temporal import TemporalConfig
        from alexdoor_xas.recording.teacher import simulated_feedback_contract

        config = TemporalConfig(
            static_time_s=0.0 if args.intermediate_state else float(inspection["waypoints"][-1][0]),
            depth_interval_m=(env.capture.near_m, env.capture.far_m),
        )
        startup = None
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
        observer, io, geometry, motion, load_log, contact_log = observed_pilot_runtime(
            env,
            binding,
            robot,
            setup,
            args.operational_recipe,
            args.output,
            A1_JOINT_DELTA,
            initialization_s=setup.intermediate_preroll_s if args.intermediate_state else None,
        )
        binding = observer.binding
        events = None if args.full_a1_act else NativeTemporalEvents(env, config)
        diagnostic_prefix = None
        if args.reference_prefix_recording is not None:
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
        observer, policy = runner.observer, runner.policy
    else:
        if args.reference_recording is not None:
            from alexdoor_xas.action.spaces import A1_JOINT_DELTA

            policy = SimpleNamespace(action_space=A1_JOINT_DELTA)
        else:
            policy = B1Policy.from_checkpoint(
                args.checkpoint,
                args.family,
                binding=binding,
                runtime_asset=robot,
                device="cuda:0",
                num_inference_steps=protocol["ddim_steps"],
            )
        observer, io, geometry, motion, load_log, contact_log = observed_pilot_runtime(
            env, binding, robot, setup, args.operational_recipe, args.output, policy.action_space
        )
    reference_mode = args.reference_recording is not None
    prefix_mode = args.reference_prefix_recording is not None
    if reference_mode:
        import h5py

        from alexdoor_xas.action.spaces import A1_JOINT_DELTA

        if policy.action_space != A1_JOINT_DELTA:
            raise ValueError("Reference diagnostic requires fixed ACT A1")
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
        policy = MatchedReplay(dataset, "reference", absolute_joint_targets=absolute_targets)
    from alexdoor_xas.policies.temporal import TemporalConfig

    withdrawal_probe = args.diagnostic_release_turn_deg is not None
    normal_learned = not (
        withdrawal_probe
        or teacher
        or args.intermediate_state
        or reference_mode
        or prefix_mode
        or takeover_mode
    )
    full_task_eligible = normal_learned and not args.observed_ik_approach
    recording = RolloutWriter(
        args.output / "rollout.hdf5",
        dict(
            episode_id=args.output.name,
            observation_config=TemporalConfig(
                static_time_s=0.0
                if args.intermediate_state
                else float(inspection["waypoints"][-1][0]),
                depth_interval_m=(env.capture.near_m, env.capture.far_m),
            ).to_dict(),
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
            purpose="sensor_only_a1_demonstration"
            if teacher
            else "operational_reference_diagnostic"
            if reference_mode
            else "observed_turn_withdrawal_diagnostic"
            if withdrawal_probe
            else "sensor_teacher_takeover_diagnostic"
            if takeover_mode
            else "observed_prefix_phase_diagnostic"
            if prefix_mode
            else "intermediate_phase_diagnostic"
            if args.intermediate_state
            else "observed_ik_acquisition_with_learned_push"
            if args.observed_ik_approach
            else "learned_rollout_evaluation",
            intermediate_state=str(args.intermediate_state) if args.intermediate_state else None,
            full_task_eligible=full_task_eligible,
            reference_recording=str(args.reference_recording) if reference_mode else None,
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
    from alexdoor_xas.recording.teacher import simulated_feedback_contract

    recording.file["metadata"].attrs["feedback_contract"] = json.dumps(
        simulated_feedback_contract(env)
    )
    native_contacts = (args.output / "evaluator-native-contacts.jsonl").open("x")
    evaluator_states = (args.output / "evaluator-control-state.jsonl").open("x")
    pending = None
    applied_evaluation_goal = None
    peak_angle = peak_force = 0.0
    peak_torque = None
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

    recording.file["commands"].attrs["kind_codes"] = json.dumps(
        dict(inspection_hold=0, joints=1, delta=2, pose=3)
    )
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
                stage = takeover.teacher.phase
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
                intended = [
                    c for c in contact["contacts"] if c["category"] in ("positive", "negative")
                ]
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
    prediction_policy = policy
    predict, prediction_ms = (None if teacher or reference_mode else prediction_policy.predict), []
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
        prediction_policy.predict = measured_predict
    if not args.temporal_act:
        runner = B1Runner(
            policy,
            observer,
            io,
            n_action_steps=1 if teacher else None if reference_mode else protocol["replan_ticks"],
            admission_source=motion,
        )
    follow_turn = a1_recipe.get("follow_observed_panel_turn", False)
    if not isinstance(follow_turn, bool) and follow_turn != "when_lagging":
        raise ValueError("Use true, false or when_lagging for panel turn tracking")
    if args.temporal_act or teacher:
        from alexdoor_xas.policies.observed_a1 import ObservedOpening

        coast_time = a1_recipe.get("release_coast_time_s")
        if coast_time is not None and (
            not normal_learned
            or not args.temporal_act
            or (args.release_checkpoint is None and not args.full_a1_act)
        ):
            raise ValueError("Coasting withdrawal requires an ordinary learned release")
        runner.observed_opening = ObservedOpening(
            setup,
            io.dt,
            opening_goal_deg=a1_recipe["observed_hold_goal_deg"] if retained_hold else None,
            hold_ramp_s=hold_ramp_s if count_hold_ramp else 0.0,
            coast_time_s=coast_time,
            passive_finish=args.full_a1_act,
            track_panel_turn=bool(follow_turn),
        )
    if args.joint_approach_checkpoint:
        from alexdoor_xas.policies.joint_approach import JointApproach

        runner.joint_approach = JointApproach(args.joint_approach_checkpoint, robot, io.dt)
    elif args.observed_ik_approach:
        runner.joint_approach = make_sensor_teacher(binding, io, motion)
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
    delayed_geometry = (
        geometry is not None and case.get("geometry_clock") == "measured_processing_delay"
    )
    inspection_wait = 0.0
    if delayed_geometry and (teacher or args.temporal_act):
        inspection_wait = float(
            json.loads(args.operational_recipe.read_text()).get(
                "inspection_geometry_wait_s", setup.horizon_s
            )
        )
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
        success_key = "reference_cycle_success" if reference_mode or teacher else "task_success"
        episode_passed = False if physical_result is None else physical_result[success_key]
        if args.temporal_act or teacher:
            episode_passed &= result.reason == "observed_task_complete"
        phase_passed = bool(episode_passed and args.intermediate_state)
        episode_passed &= not (
            prefix_mode or takeover_mode or withdrawal_probe or args.observed_ik_approach
        )
        episode_passed &= not bool(args.intermediate_state)
        outcome = dict(
            passed=episode_passed,
            intermediate_phase_success=phase_passed,
            full_task_eligible=full_task_eligible,
            termination=result.reason,
            learned_commands=(
                physical_result["learned_commands"]
                if physical_result is not None
                else 0
                if reference_mode or teacher
                else result.control_steps - observed_ik_commands
            ),
            reference_commands=(
                physical_result["reference_commands"]
                if physical_result is not None
                else result.control_steps
                if reference_mode or teacher
                else 0
            ),
            physical_evaluation=(
                "unavailable_frozen_reference" if physical_result is None else physical_result
            ),
            qualification=False,
        )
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
        recording.close()
        native_contacts.close()
        evaluator_states.close()
        motion.close()
        load_log.close()
        contact_log.close()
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
        finally:
            geometry.close()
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
    push_transitions = []
    replan_ticks = (
        1 if args.full_a1_act else policy.policy.n_action_steps if args.temporal_act else None
    )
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
        passed=episode_passed,
        recording_complete=recording_complete,
        intermediate_phase_success=phase_passed,
        full_task_eligible=full_task_eligible,
        intermediate_state=str(args.intermediate_state) if args.intermediate_state else None,
        physical_evaluation=physical_result,
        prescribed_material_evaluation=material_evaluation.result()
        if material_evaluation
        else None,
        runner=asdict(result),
        family=args.family,
        action_space=policy.action_space,
        checkpoint=str(args.checkpoint),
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
                if panel_yaw_step is not None
                else None,
                weak_contact_updates=runner.panel_alignment.weak_contact_updates
                if support_weak_load
                else None,
                max_requested_panel_yaw_step_rad=runner.panel_alignment.max_requested_panel_yaw_step_rad
                if panel_yaw_step is not None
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
        scope=(
            "sensor_only_a1_demonstration"
            if teacher
            else "operational_reference_diagnostic"
            if reference_mode
            else "observed_turn_withdrawal_diagnostic"
            if withdrawal_probe
            else "sensor_teacher_takeover_diagnostic"
            if takeover_mode
            else "observed_prefix_phase_diagnostic"
            if prefix_mode
            else "intermediate_phase_diagnostic"
            if args.intermediate_state
            else "observed_ik_acquisition_with_learned_push"
            if args.observed_ik_approach
            else "operational_rollout_attempt_no_admission_bypass"
        ),
        reference_recording=str(args.reference_recording) if reference_mode else None,
        reference_commands=(
            physical_result["reference_commands"]
            if physical_result is not None
            else result.control_steps
            if reference_mode or teacher
            else 0
        ),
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
        policy_commands=(
            physical_result["learned_commands"]
            if physical_result is not None
            else 0
            if reference_mode or teacher
            else result.control_steps - observed_ik_commands
        ),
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


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        traceback.print_exc()
        code = 130
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
