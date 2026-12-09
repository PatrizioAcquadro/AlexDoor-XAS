#!/usr/bin/env python3
"""Run a predeclared development case with the preserved December 6 A1 bundle."""

import argparse
import json
import math
import os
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


def score(directory):
    """Read passive control rows and the completed recording using the frozen criteria."""
    import h5py
    import numpy as np

    from alexdoor_xas.qualification.pilot_evaluation import coasting_finish_result
    from alexdoor_xas.qualification.synthetic_probe import ProbeSetup
    from alexdoor_xas.recording.b1 import PHASES

    report = read(directory / "report.json")
    runtime = read(directory / "runtime.json")
    with h5py.File(directory / "rollout.hdf5", "r") as recording:
        complete = bool(recording.attrs["complete"]) and report["recording_complete"]
        stages = recording["commands/stage"][:]
        commands = recording["commands/learned"][:]
        images = recording.get("captures/rgb")
        rgb = images[0] if images is not None and len(images) else None
    stage = PHASES[stages[-1]] if len(stages) and stages[-1] >= 0 else "inspection"
    with (directory / "evaluator-control-state.jsonl").open() as stream:
        rows = [row for row in map(json.loads, stream) if "opening_angle_rad" in row]
    physical = report["physical_evaluation"]
    if (
        not complete
        or not rows
        or not report["full_task_eligible"]
        or physical["reference_commands"]
    ):
        raise ValueError("Missing complete ordinary, unassisted recording")
    if int(commands.sum()) != physical["learned_commands"]:
        raise ValueError("Recorded learned commands disagree with the passive evaluator")
    setup = ProbeSetup(**runtime["setup"])
    finish = coasting_finish_result(report, rows, setup, runtime["control_dt"])
    if finish != report["coasting_finish"]:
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
        loaded_hold=report["passed"],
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


def run_case(case, root):
    from alexdoor_xas.qualification.pilot_reference import matched_reference

    asset, condition = case["asset_id"], case["condition"]
    root.mkdir(parents=True, exist_ok=False)
    save(root / "case.json", case)
    common = [
        "--asset-root",
        ASSETS,
        "--asset-id",
        asset,
        "--condition",
        condition,
        "--protocol",
        PROTOCOL,
        "--setup",
        BUNDLE / "setup.json",
        "--operational-recipe",
        BUNDLE / "operational.json",
    ]
    environment = dict(
        os.environ,
        ISAAC_PHYSICS_PROFILE=STEEL,
        OPENCV_FOR_THREADS_NUM="2",
        OPENBLAS_NUM_THREADS="1",
    )

    def run(mode, output, extra):
        with output.with_suffix(".log").open("x") as log:
            result = subprocess.run(
                [
                    "scripts/isaac-run.sh",
                    BUNDLE / "runtime/scripts/pilot_physics.py",
                    mode,
                    *common,
                    *extra,
                    "--output",
                    output,
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(f"{output} exited {result.returncode}", flush=True)
        return result.returncode

    sources = [root / f"reference-{i}" for i in (1, 2)]
    for source in sources:
        run("reference-trial", source, [])
    try:
        reference = matched_reference(*sources)
        save(root / "reference.json", reference)
        if reference["status"] != "qualified":
            raise ValueError(f"Reference status {reference['status']}: {reference['reason']}")
    except (OSError, ValueError, KeyError) as error:
        save(
            root / "result.json",
            dict(
                status="unavailable",
                first_failure_stage="reference",
                reason=str(error),
            ),
        )
        return
    output = root / "policy"
    run(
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
            "--expert-reference",
            root / "reference.json",
            "--rollout-compression",
            "lzf",
        ],
    )
    try:
        result = score(output)
    except (OSError, ValueError, TypeError, KeyError) as error:
        report_path = output / "report.json"
        report = read(report_path) if report_path.is_file() else {}
        result = dict(
            status="interrupted",
            first_failure_stage="execution_or_recording",
            reason=str(error),
            termination=report.get("termination", report.get("error")),
        )
    save(root / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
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
    if args.action == "run":
        if len(set(args.assets)) != len(args.assets) or set(args.assets) - cases.keys():
            parser.error("Select distinct predeclared development identities")
        for asset in args.assets:
            run_case(cases[asset], args.output / asset / cases[asset]["condition"])
    else:
        print(json.dumps(list(cases.values()), indent=2))


if __name__ == "__main__":
    main()
