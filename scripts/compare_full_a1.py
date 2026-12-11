"""Recheck full-task Steel recordings on CUDA and pair them with revision 13."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from alexdoor_xas.assets.identity import RobotAssetRef
from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.dataset.full_a1 import DOORS, sensor_geometry
from alexdoor_xas.kinematics.purdue_chain import PurdueChain
from alexdoor_xas.policies.act.full_a1 import FullTaskACT
from alexdoor_xas.qualification.contracts import sha256_file
from alexdoor_xas.qualification.pilot_evaluation import coasting_finish_result
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.a1_frozen_development import read, reference_independent_contact  # noqa: E402
from scripts.score_full_a1 import recheck_stops, recorded_arm, require, sensor_check  # noqa: E402


def panel(baseline):
    freeze = read(baseline / "freeze.json")
    paired = read(baseline / "results/final-review/paired-results.json")
    require(
        freeze["revision"] == 13
        and freeze["checkpoint_sha256"] == paired["checkpoint_sha256"]
        and freeze["doors"] == {door: asset for asset, door in DOORS.items()},
        "Expected the frozen revision 13 comparison",
    )
    episodes = read(baseline / "protocol.json")["episodes"]
    require(
        all(e["split"] == "train" and e["asset_id"] in DOORS for e in episodes),
        "Expected D1 and D2 training cases",
    )
    cases = {f"{DOORS[e['asset_id']]}-{e['condition']}": e for e in episodes}
    results = {r["case"]: r for r in paired["cases"]}
    require(
        len(cases) == len(episodes) == len(paired["cases"]) == 20
        and cases.keys() == results.keys(),
        "Incomplete or duplicate baseline cases",
    )
    return cases, results


def record(baseline, checkpoint, name, output):
    """Run the checkout's controller with the archived reset, recipe and calibration."""
    cases, _ = panel(baseline)
    require(name in cases, f"Unknown revision 13 case: {name}")
    case = cases[name]
    require(
        read(baseline / "configs/perception_inspection.json")
        == read(PROJECT / "configs/perception_inspection.json"),
        "Current inspection schedule differs from revision 13",
    )
    start = case["condition"].split("-", 1)[1]
    # The archived geometry recipe resolves these two names against its source tree.
    # Bind them explicitly so the current checkout never substitutes a different recipe.
    geometry = read(baseline / "geometry.json")
    for field in ("point2pose_selected_path", "inspection_path"):
        geometry[field] = str(baseline / geometry[field])
    recipe = read(baseline / "operational.json")
    recipe["geometry_recipe"] = str(output / "geometry.json")
    output.mkdir(parents=True)
    for filename, data in (("geometry.json", geometry), ("operational.json", recipe)):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n")
    run = output / name
    command = [
        PROJECT / "scripts/isaac-run.sh",
        PROJECT / "scripts/pilot_physics.py",
        "rollout",
        "--temporal-act",
        "--full-a1-act",
        "--family",
        "act",
        "--checkpoint",
        checkpoint,
        "--asset-root",
        "datasets/doors/b1",
        "--asset-id",
        case["asset_id"],
        "--protocol",
        "protocol.json",
        "--condition",
        case["condition"],
        "--setup",
        f"setup-{start}.json",
        "--operational-recipe",
        output / "operational.json",
        "--rollout-compression",
        "lzf",
        "--output",
        run,
    ]
    env = dict(
        os.environ,
        ISAAC_PHYSICS_PROFILE="newton_steel_native",
        OPENCV_FOR_THREADS_NUM="2",
        OPENBLAS_NUM_THREADS="1",
    )
    process = subprocess.run(command, cwd=baseline, env=env)
    # There is no matched expert for this panel. Exit 1 with a complete report
    # is expected until the independent open-and-clear evaluator runs.
    if process.returncode not in (0, 1) or not (run / "report.json").is_file():
        process.check_returncode()
        raise ValueError("Missing rollout report")
    return run


def check_runtime(baseline, case, runtime, q0):
    """Match the centered calibration, varying only the declared reset and host."""
    door = DOORS[case["asset_id"]]
    centered = baseline / "fleet/centered" / door
    original = read(centered / "runtime.json")
    start = case["condition"].split("-", 1)[1]
    initial = read(baseline / f"setup-{start}.json")["initial_joints"]
    expected = dict(original["setup"], initial_joints=initial)
    varying = {
        "setup_path",
        "setup",
        "condition",
        "seed",
        "door_translation_xy_m",
        "device",
        "urdf",
    }
    require(
        {k: v for k, v in runtime.items() if k not in varying}
        == {k: v for k, v in original.items() if k not in varying}
        and runtime["setup"] == expected
        and runtime["seed"] == case["seed"]
        and runtime["condition"] == case["condition"]
        and runtime.get("door_translation_xy_m", [0, 0]) == case["door_translation_xy_m"]
        and sha256_file(runtime["urdf"]) == original["robot_asset"]["sha256"],
        "Runtime, robot or reset differs from the frozen case",
    )
    offset = [initial[j] - original["setup"]["initial_joints"][j] for j in ARM_JOINTS]
    np.testing.assert_allclose(
        q0 - read(centered / "initial-joints.json"), offset, atol=1e-5, rtol=0
    )


def replay(checkpoint, root, f, meta, calibration, runtime, arm):
    """Recreate every request from the sensor history and last applied target."""
    times, q, dq, learned, targets, requests = arm
    if not learned.any():
        return None
    static = meta["observation_config"]["static_time_s"]
    capture = np.flatnonzero(np.abs(f["captures/time_s"][:] - static) < 1e-9).item()
    depth = {k: f["captures"][k][capture] for k in ("depth_m", "valid_depth")}
    binding = SimpleNamespace(config={"inspection": meta["inspection"]})
    actor = FullTaskACT(checkpoint, binding, RobotAssetRef.from_dict(meta["robot_asset"]), None)
    actor.set_force_sensor(PurdueChain(runtime["urdf"], device="cuda"), calibration["root_world"])
    log = root / "operational-contact.jsonl"
    poses = {int(r[0]): r[1:] for r in sensor_geometry(log)}
    loads = {}
    with log.open() as stream:
        for row in map(json.loads, stream):
            tick = round(row["time_s"] / runtime["control_dt"])
            load = SimpleNamespace(
                **{
                    k: row[k]
                    for k in (
                        "time_s",
                        "interval_normal_estimate_n",
                        "normal_force_lower_n",
                        "status",
                        "reason",
                    )
                }
            )
            require(loads.setdefault(tick, load) == load, "Conflicting pressure at one tick")
    predictions = []
    generation = f["control/generation"][:]
    for i, now in enumerate(times[:-1]):
        sensor = dict(time_s=now, joint_position=q[i], joint_velocity=dq[i])
        if abs(now - static) < 1e-9:
            sensor.update(depth)
        actor.history.append(sensor, generation[i])
        if learned[i]:
            snap = actor.history.snapshot(now, generation[i], targets[i - 1], poses[i])
            actor.load_observation(snap, loads[i] if predictions else None)
            predictions.append(actor.predict(snap)[0])
    # The frozen replay tolerance applies to the requested delta, before actuator clipping.
    np.testing.assert_allclose(predictions, requests[learned], atol=1e-7, rtol=0)
    return float(np.max(np.abs(predictions - requests[learned])))


def score(root, baseline, cases, checkpoint):
    report = read(root / "report.json")
    protocol = read(baseline / "protocol.json")
    if "rollout_max_ticks" in report or "inference_seed" in report:
        require(
            all(
                report.get(key) == protocol[key] for key in ("rollout_max_ticks", "inference_seed")
            ),
            "Different rollout budget or inference seed",
        )
    terminal = root / "operational-perception-terminal.json"
    if terminal.exists():
        error = str(read(terminal).get("error"))
        require(
            not any(
                x in error for x in ("CompileError", "ModuleNotFoundError", "CUDA out of memory")
            ),
            f"Perception infrastructure failure: {error}",
        )
    runtime = read(root / "runtime.json")
    # A recording copied from another host may name its original local URDF.
    # check_runtime still requires the exact robot digest.
    if not Path(runtime["urdf"]).is_file():
        runtime["urdf"] = read(baseline / "freeze.json")["external_robot"]["urdf"]
    dt = runtime["control_dt"]
    setup = ProbeSetup(**runtime["setup"])
    require(
        report["full_task_eligible"]
        and report["full_a1_act"]
        and report["recording_complete"]
        and report["observed_opening_goal_deg"] == 42
        and report["reference_commands"] == 0
        and report["withdrawal_reference"] == "last_confirmed_contact",
        "Expected a complete, ordinary unassisted full-task recording",
    )
    with h5py.File(root / "rollout.hdf5") as f:
        meta = json.loads(f["metadata"].attrs["episode"])
        calibration = json.loads(f["metadata"].attrs["calibration"])
        name = f"{DOORS[meta['asset_id']]}-{meta['condition']}"
        require(name in cases, f"Outside revision 13 panel: {name}")
        case = cases[name]
        require(
            f.attrs["complete"]
            and meta["full_task_eligible"]
            and not meta["intermediate_state"]
            and meta["purpose"] == "learned_rollout_evaluation"
            and meta["family"] == "act"
            and meta["seed"] == case["seed"]
            and meta["split"] == case["split"] == "train"
            and meta["action_space"] == "A1_joint_delta"
            and meta["physics_profile"] == "newton_steel_native"
            and meta["geometry_clock"] == "synchronous_simulation"
            and meta["lighting_scale"] == case["lighting_scale"] == 0.9,
            "Unmatched recording",
        )
        arm = recorded_arm(f, meta, dt)
        times, q, dq, learned, targets, requests = arm
        check_runtime(baseline, case, runtime, q[0])
        n = int(learned.sum())
        require(
            n == report["runner"]["control_steps"] == report["policy_commands"],
            "Unaccounted policy commands",
        )
        if n:
            ticks = np.flatnonzero(learned)
            require(ticks[0] > 0, "Missing inspection")
            previous = targets[ticks - 1]
            step = 0.9 * setup.max_joint_speed * dt
            bounded = np.clip(q[ticks] + requests[ticks], previous - step, previous + step)
            bounded = np.clip(bounded, *np.asarray(runtime["physical_joint_limits_rad"]).T)
            np.testing.assert_allclose(bounded, targets[ticks], atol=2e-7, rtol=0)
        error = replay(checkpoint, root, f, meta, calibration, runtime, arm)

    with (root / "evaluator-control-state.jsonl").open() as stream:
        require(json.loads(next(stream))["time_s"] == 0, "Missing initial evaluator state")
        rows = list(map(json.loads, stream))
    np.testing.assert_allclose([r["time_s"] for r in rows], times[1:], atol=1e-8, rtol=0)
    np.testing.assert_array_equal([r["learned_command"] for r in rows], learned)
    require(not any(r["reference_command"] for r in rows), "Reference commands in evaluator")
    physical = reference_independent_contact(rows, setup, dt, runtime["physics_substeps"])
    report["physical_evaluation"] = physical
    recheck_stops(root, report, runtime, setup)
    finish = coasting_finish_result(report, rows, setup, dt)
    sensor = sensor_check(root, report, setup, dt, q, dq, times, calibration, runtime["urdf"])
    return name, dict(
        physical=bool(finish["physical"]),
        recognized=bool(n and finish["passed"] and sensor["complete"]),
        runner=report["runner"]["reason"],
        stop_2s=report["post_stop"]["passed"],
        stop_4s=report["post_stop_diagnostic"]["passed"],
        violations=physical["physical_violations"],
        final_opening_deg=float(np.rad2deg(rows[-1]["opening_angle_rad"])),
        retained_open_clear_s=finish["retained_clear_s"],
        sensor=sensor,
        cuda_requests=n,
        max_request_error_rad=error,
        gpu=runtime["device"],
        budget_verified="rollout_max_ticks" in report,
        recording=str(root),
    )


def paired_summary(reference, scores):
    """Keep a partial run on its actual denominator and identify regressions by case."""
    paired = {}
    for name, result in scores:
        require(name not in paired, f"Duplicate candidate case: {name}")
        original = reference[name]
        paired[name] = dict(
            revision13=original["revision13"], baseline_host=original["host"], candidate=result
        )
    missing = sorted(reference.keys() - paired.keys())
    return dict(
        paired=len(paired),
        missing=missing,
        scope="partial" if missing else "full_panel",
        totals={
            metric: {
                side: sum(row[side][metric] for row in paired.values())
                for side in ("revision13", "candidate")
            }
            for metric in ("physical", "recognized")
        },
        changes={
            metric: {
                name: "gained" if row["candidate"][metric] else "lost"
                for name, row in paired.items()
                if row["revision13"][metric] != row["candidate"][metric]
            }
            for metric in ("physical", "recognized")
        },
        cases=paired,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "compare"))
    parser.add_argument("baseline", type=Path, help="Verified, unpacked revision 13 snapshot")
    parser.add_argument("checkpoint", type=Path, help="Candidate ACT checkpoint for CUDA replay")
    parser.add_argument(
        "inputs", nargs="+", help="One case name to record or run directories to compare"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh directory or comparison JSON"
    )
    args = parser.parse_args()
    baseline, checkpoint, output = (
        args.baseline.resolve(),
        args.checkpoint.resolve(strict=True),
        args.output.resolve(),
    )
    if output.exists():
        parser.error("Use a fresh output path")
    if args.mode == "record":
        if len(args.inputs) != 1:
            parser.error("Record one declared case per process")
        runs = [record(baseline, checkpoint, args.inputs[0], output)]
        output = output / "comparison.json"
    else:
        runs = [Path(path).resolve() for path in args.inputs]
    cases, reference = panel(baseline)
    result = paired_summary(reference, (score(run, baseline, cases, checkpoint) for run in runs))
    result["checkpoint_sha256"] = sha256_file(checkpoint)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["scope"], result["paired"], "paired cases", result["totals"], output)
