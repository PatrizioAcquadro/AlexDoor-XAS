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


def main(argv=None):
    parser = pilot_parser()
    args = parser.parse_args(argv)
    validate_mode(parser, args)
    protocol = json.loads(args.protocol.read_text())
    validate_policy(parser, args, protocol)
    case = select_case(parser, args, protocol)
    entry = validate_inputs(parser, args, protocol, case)
    with ExitStack() as runtime:
        return run_pilot(args, protocol, case, entry, runtime)


def pilot_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
    parser.add_argument("--recording", type=Path, help="Replay only: recorded episode")
    parser.add_argument(
        "--space",
        choices=("A1_joint_delta", "A2_ee_delta"),
        help="Replay only: labels to dispatch. Rollout uses the policy action space.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Learned rollout checkpoint")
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
    return parser


def validate_mode(parser, args):
    if args.diagnostic_hold_s is not None and args.mode != "reference-trial":
        parser.error("--diagnostic-hold-s requires reference-trial")
    if args.diagnostic_goal_deg is not None and args.diagnostic_hold_s is None:
        parser.error("--diagnostic-goal-deg requires --diagnostic-hold-s")
    if args.mode == "replay":
        if args.recording is None or args.space is None:
            parser.error("Replay needs --recording and --space")
    elif args.recording is not None or args.space is not None:
        parser.error(
            "--recording and --space are replay-only. Rollout uses the policy action space"
        )
    if args.mode == "rollout":
        if args.family is None or args.operational_recipe is None:
            parser.error("Rollout requires --family and --operational-recipe")
        if (args.checkpoint is None) == (args.reference_recording is None):
            parser.error("Rollout requires exactly one of --checkpoint and --reference-recording")
    elif args.checkpoint or args.family or args.reference_recording:
        parser.error("--checkpoint, --family and --reference-recording require rollout")
    if args.mode in ("demonstrate", "reference-trial") and not args.operational_recipe:
        parser.error("Sensor-only demonstration and reference trials require an operational recipe")
    if args.expert_reference and args.mode not in ("rollout", "demonstrate"):
        parser.error("--expert-reference requires rollout or demonstrate")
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
    if args.reference_recording is not None and args.family != "act":
        parser.error("Reference diagnostic requires --family act")
    if args.intermediate_state and not (args.mode == "collect" or args.temporal_act):
        parser.error("Intermediate start requires collection or temporal ACT phase diagnostic")
    if args.interrupt_after_commands is not None and args.mode != "collect":
        parser.error("Interruption is collection-only")
    if args.interrupt_after_commands is not None and args.interrupt_after_commands < 1:
        parser.error("Interruption command count must be positive")


def validate_policy(parser, args, protocol):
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


def select_case(parser, args, protocol):
    frozen = "frozen_temporal_a1" in protocol
    declared = (
        protocol.get("evaluation_panel", protocol.get("episodes", ()))
        if frozen or args.mode in ("rollout", "demonstrate")
        else protocol["episodes"]
    )
    args.condition = args.condition or protocol.get("condition", "nominal")
    selected = [
        e
        for e in declared
        if e["asset_id"] == args.asset_id
        and e.get("condition", protocol.get("condition", "nominal")) == args.condition
    ]
    if len(selected) != 1 or (not frozen and selected[0]["split"] not in ("train", "development")):
        parser.error("Select one declared condition. Sealed identities require a frozen A1 panel")
    case = selected[0]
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
        or case["split"] != "train"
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
    campaign = case.get("collection_case")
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
    lighting_scale = float(case.get("lighting_scale", 1.0))
    if not math.isfinite(lighting_scale) or lighting_scale <= 0:
        parser.error("Declared simulated lighting scale must be finite and positive")
    return case


def validate_inputs(parser, args, protocol, case):
    from alexdoor_xas.qualification.b1_runtime import NATIVE_STEEL_PROFILE, native_selected
    from alexdoor_xas.qualification.corpus import load_corpus

    if native_selected() and os.environ["ISAAC_PHYSICS_PROFILE"] != NATIVE_STEEL_PROFILE:
        parser.error("RGB-D policy pilots require the native OVRTX camera for Steel")
    corpus = load_corpus(REPO / "datasets/doors/b1/corpus.json", REPO)
    entry = next((e for e in corpus["doors"] if e["asset_id"] == args.asset_id), None)
    if entry is None or entry["split"] != case["split"]:
        raise ValueError("Pilot identity differs from frozen corpus split")
    if "frozen_temporal_a1" in protocol:
        from alexdoor_xas.qualification.a1_panel import validate_panel, verify_frozen_run

        validate_panel(
            protocol.get("evaluation_panel", protocol.get("episodes", ())), corpus["doors"]
        )
        verify_frozen_run(
            protocol, args, os.environ.get("ISAAC_PHYSICS_PROFILE", "isaacsim_physx"), REPO
        )
    folder = args.asset_root / args.asset_id
    for name in ("prepared.json", "recipe.json", "candidate.json"):
        if (folder / name).read_bytes() != (
            REPO / "datasets/doors/b1" / args.asset_id / name
        ).read_bytes():
            raise ValueError(f"Different prepared input: {name}")
    args.setup = args.setup or REPO / corpus["setup"]["path"]
    return entry


def run_pilot(args, protocol, case, entry, runtime):
    from alexdoor_xas.qualification.b1_runtime import native_selected, screen_initial_state

    condition = args.condition
    campaign = case.get("collection_case")
    lighting_scale = float(case.get("lighting_scale", 1.0))
    frozen = "frozen_temporal_a1" in protocol
    native = native_selected()
    folder = args.asset_root / args.asset_id
    args.output.mkdir(parents=True, exist_ok=False)
    if frozen:
        write_json(
            args.output / "frozen-case.json",
            dict(mode=args.mode, case=case, freeze=protocol["frozen_temporal_a1"]),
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
            args.setup,
            args.operational_recipe,
            os.environ.get("ISAAC_PHYSICS_PROFILE", "isaacsim_physx"),
            REPO,
        )
        write_json(
            args.output / "development-case.json",
            dict(case=case, checkpoint_sha256=sha256_file(args.checkpoint), settings=settings),
        )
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
        recipe = json.loads(args.operational_recipe.read_text())
        inspection = acquisition_inspection(inspection, recipe.get("inspection_acquisition"))
    setup_values = json.loads(args.setup.read_text())
    for field in ("door_mass_scale", "door_hinge_damping"):
        if field in case:
            setup_values[field] = case[field]
    setup = ProbeSetup(**setup_values)
    setup.neck = tuple(inspection["waypoints"][-1][1:])
    door = PreparedDoor(
        folder,
        json.loads((folder / "prepared.json").read_text()),
        json.loads((folder / "recipe.json").read_text()),
        translation_xy_m=case.get("door_translation_xy_m", (0.0, 0.0)),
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
    cfg.seed = case["seed"]
    cfg.camera_mount_pitch_rad = inspection["mount_pitch_rad"]
    stop_diagnostic_s = 0.0
    if args.operational_recipe is not None:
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
        case.get("collection_budget", protocol.get("collection_budget", {}))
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
            setup_path=str(args.setup.resolve()),
            condition=condition,
            seed=cfg.seed,
            **(
                {"door_translation_xy_m": door.translation_m[:2].tolist()}
                if door.translation_m.any()
                else {}
            ),
            evaluation_tier=case.get("tier"),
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
            screen_initial_state(env, door, setup, args.output, write_json=write_json)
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
                episode_id=case.get("episode_id", f"{args.asset_id}-{condition}-pilot"),
                condition=condition,
                lighting_scale=lighting_scale,
                seed=cfg.seed,
                setup=setup.to_dict(),
                teacher="frozen_arm_expert_with_inspection",
                full_cycle_correction=case.get("full_cycle_correction"),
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
            if case.get("completion_hold_max_s") is not None:
                if campaign is not None or intermediate is not None:
                    raise ValueError("Task-goal hold requires complete collection")
                task_hold = dict(
                    required_opening_deg=protocol["collection_required_opening_deg"][args.asset_id],
                    minimum_s=setup.hold_settle_s,
                    maximum_s=float(case["completion_hold_max_s"]),
                    handoff_at_required_opening=bool(case.get("completion_opening_handoff", False)),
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
                    full_cycle_correction=case.get("full_cycle_correction"),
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
            from alexdoor_xas.policies.pilot_rollout import rollout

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


def cli():
    """Flush output and exit before Kit can override the process status."""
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


if __name__ == "__main__":
    cli()
