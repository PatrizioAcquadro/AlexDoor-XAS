#!/usr/bin/env python3
"""Run a predeclared development case with the preserved December 6 A1 bundle."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

BUNDLE = Path("outputs/evidence/a1-sensor-policy-20261201/two-door-a1-policy")
PROTOCOL = Path("configs/a1_frozen_development_pilot.json")
ASSETS = Path("datasets/doors/b1")
STEEL = "newton_steel_native"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_protocol():
    protocol = read(PROTOCOL)
    baseline = read(BUNDLE / "lighting.json")
    if any(protocol[key] != value for key, value in baseline.items() if key != "episodes"):
        raise ValueError("Pilot inference settings differ from the original baseline")
    dim = [
        {key: case[key] for key in ("condition", "lighting_scale", "seed")}
        for case in baseline["episodes"]
        if case["condition"] == "dim"
    ]
    if len(dim) != 2 or dim[0] != dim[1] or protocol["reference_repeats"] != 2:
        raise ValueError("Expected the original matched dim case and two independent references")
    assets = {
        row["asset_id"]
        for row in read(ASSETS / "corpus.json")["doors"]
        if row["split"] == "development"
    }
    cases = protocol["episodes"]
    expected = [dict(dim[0], asset_id=asset, split="development") for asset in sorted(assets)]
    if len(assets) != 6 or sorted(cases, key=lambda row: row["asset_id"]) != expected:
        raise ValueError("Pilot must cover exactly the six centered development identities")
    return {case["asset_id"]: case for case in cases}


def reference_independent_contact(rows, setup, dt, substeps):
    """Recover the bundled evaluator's loaded-contact window from passive rows."""
    from alexdoor_xas.qualification.synthetic_probe import ContactLoad, SustainedAngle

    contact = ContactLoad(
        setup.contact_force_window_s, setup.loaded_force_n, setup.contact_gap_tolerance_m
    )
    sustain = SustainedAngle(setup.sustain_s)
    violations = set()
    previous = None
    for row in rows:
        time = row["time_s"]
        forces, gaps = row["native_force_n"], row["native_gap_m"]
        if (
            (previous is not None and abs(time - previous - dt) > 1e-8)
            or len(forces) != substeps
            or len(gaps) != substeps
            or not all(math.isfinite(force) for force in forces)
        ):
            raise ValueError("Incomplete passive control-state or native contact samples")
        previous = time
        gap = max(gaps) if None not in gaps else None
        loaded = contact.update(time, sum(forces) / substeps, gap)
        violations.update(row["physical_violations"])
        valid = bool(
            loaded
            and not row["physical_violations"]
            and row["footprint_inside"]
            and row["learned_command"]
        )
        row.update(loaded=loaded, valid_contact=valid)
        sustain.update(time, row["opening_angle_rad"], valid)
    return dict(
        controlled_opening_deg=math.degrees(sustain.maximum or 0.0),
        reference_commands=0,
        physical_violations=sorted(violations),
    )


def score(directory):
    """Read passive control rows and the completed recording using the frozen criteria."""
    import h5py
    import numpy as np

    from alexdoor_xas.qualification.pilot_evaluation import coasting_finish_result
    from alexdoor_xas.qualification.synthetic_probe import ProbeSetup
    from alexdoor_xas.recording.b1 import PHASES

    report = read(directory / "report.json")
    runtime = read(directory / "runtime.json")
    perception = directory / "perception"
    if not (perception / "startup.json").is_file() and any(perception.glob("*/sam3.log")):
        raise ValueError("Perception workers did not finish startup; see the retained worker logs")
    with h5py.File(directory / "rollout.hdf5", "r") as recording:
        complete = bool(recording.attrs["complete"]) and report["recording_complete"]
        stages = recording["commands/stage"][:]
        commands = recording["commands/learned"][:]
        images = recording.get("captures/rgb")
        rgb = images[0] if images is not None and len(images) else None
    if len(stages) and stages[-1] >= 0:
        stage = PHASES[stages[-1]]
    elif report.get("release_park_time_s") is not None:
        stage = "stabilize"
    elif report.get("release_switch_time_s") is not None:
        stage = "release"
    elif report.get("push_switch_time_s") is not None:
        stage = "push"
    elif commands.any():
        # Ordinary A1 joint commands have no stage label before the push switch.
        stage = "approach_or_contact_acquisition"
    else:
        stage = "inspect"
    with (directory / "evaluator-control-state.jsonl").open() as stream:
        rows = [row for row in map(json.loads, stream) if "opening_angle_rad" in row]
    physical = report["physical_evaluation"]
    matched = physical is not None
    if not complete or not rows or not report["full_task_eligible"] or report["reference_commands"]:
        raise ValueError("Missing complete ordinary, unassisted recording")
    if any(row["reference_command"] for row in rows):
        raise ValueError("Passive recording contains reference commands")
    if int(commands.sum()) != sum(row["learned_command"] for row in rows):
        raise ValueError("Recorded learned commands disagree with the passive evaluator")
    setup = ProbeSetup(**runtime["setup"])
    dt = runtime["control_dt"]
    if not matched:
        physical = reference_independent_contact(rows, setup, dt, runtime["physics_substeps"])
        report["physical_evaluation"] = physical
    finish = coasting_finish_result(report, rows, setup, dt)
    if matched and finish != report["coasting_finish"]:
        raise ValueError("Recomputed open-and-clear result differs from the live report")
    stops = {}
    for key, window, duration in (
        ("stop_2s", "post_stop", 2),
        ("stop_4s", "post_stop_diagnostic", 4),
    ):
        check = report.get(window)
        stops[key] = (
            None if check is None else check["passed"] and check["duration_s"] >= duration - 1e-8
        )
    terminal = rows[-1]
    gap = terminal["surface_separation_m"]
    if finish["passed"]:
        first_failure = None
    elif not finish["sensor_complete"]:
        first_failure = stage
    elif not finish["physical"]:
        first_failure = "independent_open_and_clear"
    else:
        first_failure = "stop_2s" if not stops["stop_2s"] else "stop_4s"
    return dict(
        status="completed",
        open_and_clear=finish["passed"],
        matched_reference_available=matched,
        loaded_hold=report["passed"] if matched else None,
        loaded_sustained_deg=physical["controlled_opening_deg"],
        final_deg=math.degrees(terminal["opening_angle_rad"]),
        final_hand_clearance_mm=None if gap is None else 1000 * gap,
        sensor_complete=finish["sensor_complete"],
        **stops,
        first_failure_stage=first_failure,
        runner_reason=report["runner"]["reason"],
        recomputed_finish=finish,
        first_rgb_mean=None if rgb is None else float(np.mean(rgb)),
    )


def run_simulation(case, mode, output, extra):
    frozen_source = (BUNDLE / "runtime/src").resolve()
    checkout_package = Path("src/alexdoor_xas")
    if checkout_package.exists() and checkout_package.resolve() != frozen_source / "alexdoor_xas":
        raise ValueError("Use the isolated deployment root to keep workers on the bundled source")
    inherited_path = os.environ.get("PYTHONPATH")
    command = [
        "scripts/isaac-run.sh",
        BUNDLE / "runtime/scripts/pilot_physics.py",
        mode,
        "--asset-root",
        ASSETS,
        "--asset-id",
        case["asset_id"],
        "--condition",
        case["condition"],
        "--protocol",
        PROTOCOL,
        "--setup",
        BUNDLE / "setup.json",
        "--operational-recipe",
        BUNDLE / "operational.json",
        *extra,
        "--output",
        output,
    ]
    environment = dict(
        os.environ,
        ISAAC_PHYSICS_PROFILE=STEEL,
        OPENCV_FOR_THREADS_NUM="2",
        OPENBLAS_NUM_THREADS="1",
        # SAM3 and Point2Pose use new interpreters, without the parent's sys.path.
        PYTHONPATH=os.pathsep.join(filter(None, (str(frozen_source), inherited_path))),
    )

    with output.with_suffix(".log").open("x") as log:
        result = subprocess.run(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    print(f"{output} exited {result.returncode}", flush=True)


def run_case(case, root):
    from alexdoor_xas.qualification.pilot_reference import matched_reference

    root.mkdir(parents=True, exist_ok=False)
    save(root / "case.json", case)
    sources = [root / f"reference-{i}" for i in (1, 2)]
    for source in sources:
        run_simulation(case, "reference-trial", source, [])
    reference_path = root / "reference.json"
    try:
        reference = matched_reference(*sources)
        save(reference_path, reference)
        if reference["status"] != "qualified":
            raise ValueError(f"Reference status {reference['status']}: {reference['reason']}")
    except (OSError, ValueError, KeyError) as error:
        save(root / "reference-unavailable.json", dict(reason=str(error)))
        reference_path = None
    run_policy(case, root, reference_path, "result.json")


def run_policy(case, root, reference, result_name):
    # Match the Point2Pose subprocess's CUDA tool lookup, including cached kernels.
    cuda_bin = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin"
    search = os.pathsep.join((str(cuda_bin), os.environ.get("PATH", os.defpath)))
    if shutil.which("nvcc", path=search) is None:
        save(
            root / result_name,
            dict(
                status="unavailable",
                first_failure_stage="perception_toolkit",
                reason="Point2Pose requires nvcc in CUDA_HOME/bin or PATH",
            ),
        )
        return
    output = root / "policy"
    run_simulation(
        case,
        "rollout",
        output,
        [
            "--temporal-act",
            "--family",
            "act",
            "--checkpoint",
            BUNDLE / "approach.pt",
            "--joint-approach-checkpoint",
            BUNDLE / "joint-approach.pt",
            "--push-checkpoint",
            BUNDLE / "push.pt",
            "--release-checkpoint",
            BUNDLE / "withdrawal.json",
            "--align-learned-tool",
            "contact",
            "--calibrated-push-posture",
            "--rollout-compression",
            "lzf",
            *(["--expert-reference", reference] if reference is not None else []),
        ],
    )
    try:
        result = score(output)
    except (OSError, ValueError, TypeError, KeyError) as error:
        report = next(
            (
                read(path)
                for name in ("report.json", "failure.json")
                if (path := output / name).is_file()
            ),
            {},
        )
        result = dict(
            status="interrupted",
            first_failure_stage="execution_or_recording",
            reason=str(error),
            termination=report.get("termination", report.get("error")),
        )
    save(root / result_name, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("run", "record-without-reference"):
        run = actions.add_parser(action)
        run.add_argument("output", type=Path)
        run.add_argument("assets", nargs="+")
    rescore = actions.add_parser("score")
    rescore.add_argument("recording", type=Path)
    actions.add_parser("validate")
    args = parser.parse_args()
    sys.path.insert(0, str((BUNDLE / "runtime/src").resolve()))
    if args.action == "score":
        print(json.dumps(score(args.recording), indent=2, allow_nan=False))
        return
    cases = validate_protocol()
    if args.action == "validate":
        print(json.dumps(list(cases.values()), indent=2))
        return
    if len(set(args.assets)) != len(args.assets) or set(args.assets) - cases.keys():
        parser.error("Select distinct predeclared development identities")
    for asset in args.assets:
        case = cases[asset]
        root = args.output / asset / case["condition"]
        if args.action == "run":
            run_case(case, root)
        elif (root / "result.json").is_file():
            previous = read(root / "result.json")
            if (
                previous["status"] == "unavailable"
                and previous["first_failure_stage"] == "reference"
                and read(root / "case.json") == case
                and not (root / "policy").exists()
            ):
                run_policy(case, root, None, "unreferenced-result.json")


if __name__ == "__main__":
    main()
