"""Recheck matched Steel recordings offline and export aligned learned decisions."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.kinematics.purdue_chain import PurdueChain
from alexdoor_xas.qualification.pilot_evaluation import PilotEvaluation, coasting_finish_result
from alexdoor_xas.qualification.stop import stop_continuation_outcome
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_stop(path, duration, runtime, setup):
    dt = runtime["control_dt"]
    n = round(duration / dt)
    with np.load(path) as z:
        t = z["native_time_s"]
        values = z["values"]
        limits = np.asarray(runtime["physical_joint_limits_rad"])
        indices = [z["joint_names"].tolist().index(j) for j in ARM_JOINTS]
        q = z["joint_position"][:, indices]
        errors = []
        if (
            len(t) != n * runtime["physics_substeps"]
            or not np.allclose(np.diff(t), runtime["physics_dt"], rtol=0, atol=1e-8)
            or not np.array_equal(t, z["evaluator_time_s"])
        ):
            errors.append("native_stop_clock")
        if (
            z["evaluator_forbidden"].any()
            or not (z["evaluator_normal_force_n"] <= setup.force_limit_n).all()
        ):
            errors.append("contact")
        if not (np.abs(z["native_joint_velocity"]) <= 0.51).all():
            errors.append("speed")
        if not ((q >= limits[:, 0] - 0.005) & (q <= limits[:, 1] + 0.005)).all():
            errors.append("limits")
        return stop_continuation_outcome(values, expected_ticks=n, step_dt=dt, violations=errors)


def sensor_check(root, report, setup, dt, q, dq, times, calibration, urdf):
    """Reconstruct terminal evidence from the measured joints and observer log only."""
    observed = {}
    with (root / "operational-contact.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            normal = (r.get("decision") or {}).get("observed_normal")
            if normal is not None:
                observed.setdefault(
                    round(r["time_s"] / dt),
                    (normal, r["status"], r["finger_separation_intervals_m"]),
                )
    ticks = np.rint(times / dt).astype(int)
    if not observed:
        return dict(complete=False, observed_ticks=0)
    initial = np.array(observed[min(observed)][0])[:2]
    tail = []
    threshold = report["observed_opening_goal_deg"] - setup.tie_deg
    for tick in ticks[::-1]:
        if tick not in observed:
            break
        normal, status, intervals = observed[tick]
        x, y = normal[:2]
        angle = np.rad2deg(np.arctan2(initial[0] * y - initial[1] * x, initial @ [x, y]))
        if (
            status != "separated"
            or len(intervals) != 2
            or min(v[0] for v in intervals) < 0.01
            or abs(angle) < threshold
        ):
            break
        tail.append(angle)
    seconds = max(0, len(tail) - 1) * dt
    anchor = report["release_switch_time_s"]
    if (
        report.get("withdrawal_reference") == "last_confirmed_contact"
        and report["runner"]["reason"] == "observed_task_complete"
    ):
        last_contact = max(
            (t for t, (_, status, _) in observed.items() if status == "contact"), default=None
        )
        require(
            anchor is not None and last_contact == round(anchor / dt),
            "Not the last observed contact",
        )
    result = dict(complete=False, observed_ticks=len(observed), clear_s=seconds)
    if anchor is None or seconds < setup.stabilization_min_s - 1e-8:
        return result
    start = round(anchor / dt)
    require(start in observed and observed[start][1] == "contact", "Missing sensed anchor")
    # Batched forward kinematics of recorded encoders, with no inference or simulation.
    chain = PurdueChain(urdf, device="cpu")
    poses, _ = chain.forward(chain.array(q), with_jacobian=False)
    xyz = (np.asarray(calibration["root_world"]) @ poses.numpy())[:, :3, 3]
    origin = xyz[np.searchsorted(ticks, start)]
    retreat = max(
        (origin - xyz[i]) @ observed[t][0]
        for i, t in enumerate(ticks)
        if t >= start and t in observed and observed[t][1] in ("unloading", "separated")
    )
    window = setup.stabilization_window_s
    n = round(window / dt) + 1
    result.update(
        retreat_m=float(retreat),
        complete=bool(
            retreat >= 0.01
            and len(tail) >= n
            and np.ptp(tail[:n]) <= setup.tie_deg
            and np.linalg.norm(np.ptp(xyz[-n:], axis=0)) <= setup.material_drift_guard_m
            and np.abs(dq[-n:]).max() <= setup.max_joint_speed * dt / window
        ),
    )
    return result


def recorded_arm(f, meta, dt):
    """Verify command identity, clock and measured arm alignment before scoring."""
    u, c = f["commands"], f["control"]
    learned = u["learned"][:].astype(bool)
    require(
        np.array_equal(u["kind"][:], learned)
        and (not learned.any() or learned[np.argmax(learned) :].all()),
        "Unexpected command mode",
    )
    times = c["time_s"][:]
    np.testing.assert_allclose(u["time_s"][:], times[:-1], atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.diff(times), dt, atol=1e-8, rtol=0)
    idx = [meta["joint_names"].index(j) for j in ARM_JOINTS]
    q, dq = c["joint_position"][:, :7], c["joint_velocity"][:, :7]
    np.testing.assert_allclose(q, c["robot_joint_position"][:][:, idx], atol=1e-7, rtol=0)
    target = u["joint_target"][:][:, idx]
    req = u["request"][:, :7]
    return times, q, dq, learned, target, req


def recheck_stops(root, report, runtime, setup):
    for key, seconds in [("post_stop", 2), ("post_stop_diagnostic", 4)]:
        stop = check_stop(root / (key.replace("_", "-") + ".npz"), seconds, runtime, setup)
        require(stop["passed"] == report[key]["passed"], f"{key} score mismatch {stop}")
        report[key] = stop


def score(root, output):
    report = json.loads((root / "report.json").read_text())
    runtime = json.loads((root / "runtime.json").read_text())
    dt = runtime["control_dt"]
    setup = ProbeSetup(**runtime["setup"])
    with h5py.File(root / "rollout.hdf5") as f:
        meta = json.loads(f["metadata"].attrs["episode"])
        calibration = json.loads(f["metadata"].attrs["calibration"])
        require(
            f.attrs["complete"]
            and meta["full_task_eligible"]
            and not meta["intermediate_state"]
            and meta["action_space"] == "A1_joint_delta"
            and meta["seed"] == 6200
            and meta["lighting_scale"] == 0.9
            and meta["condition"] == "dim"
            and meta["physics_profile"] == "newton_steel_native",
            "Unmatched case",
        )
        times, q, dq, learned, target, req = recorded_arm(f, meta, dt)
        require(learned.any(), "Missing learned commands")
    original = report["physical_evaluation"]
    evaluator = PilotEvaluation(
        setup,
        original["expert_reference_deg"],
        dt,
        native_samples=runtime["physics_substeps"],
        require_stabilization=True,
        prescribed_material=False,
        retained_opening_hold=True,
    )
    with (root / "evaluator-control-state.jsonl").open() as stream:
        require(json.loads(next(stream))["time_s"] == 0, "Missing start")
        rows = [evaluator.update(json.loads(line)) for line in stream]
    np.testing.assert_allclose([r["time_s"] for r in rows], times[1:], atol=1e-8, rtol=0)
    require(
        np.array_equal(learned, [r["learned_command"] for r in rows]), "Learned command mismatch"
    )
    physical = evaluator.result()
    require(
        physical == original and physical["reference_commands"] == 0,
        "Physical score or command mismatch",
    )
    recheck_stops(root, report, runtime, setup)
    report["physical_evaluation"] = physical
    finish = coasting_finish_result(report, rows, setup, dt)
    require(finish == report["coasting_finish"], "Finish mismatch")
    sensor = sensor_check(root, report, setup, dt, q, dq, times, calibration, runtime["urdf"])
    require(sensor["complete"] == finish["sensor_complete"], f"Sensor mismatch {sensor}")
    gap = np.array([r["surface_separation_m"] for r in rows], float) * 1000
    loaded = np.array([r["valid_contact"] for r in rows])
    angle = np.rad2deg([r["opening_angle_rad"] for r in rows])
    result = dict(
        source=str(root.resolve()),
        asset=meta["asset_id"],
        reason=report["runner"]["reason"],
        checkpoint=meta["checkpoint"],
        physical=physical,
        finish=finish,
        sensor=sensor,
        stop_2s=report["post_stop"],
        stop_4s=report["post_stop_diagnostic"],
        final_deg=angle[-1],
        final_gap_mm=gap[-1],
        min_gap_mm=np.nanmin(gap[learned]),
        first_valid_contact_s=float(times[1:][loaded][0]) if loaded.any() else None,
    )
    np.savez(
        output.with_suffix(".npz"),
        time=times[:-1][learned],
        q=q[:-1][learned],
        request=req[learned],
        delta=(target - q[:-1])[learned],
        target=target[learned],
        xyz=np.array([r["tool_position"] for r in rows])[learned],
        gap=gap[learned],
        valid=loaded[learned],
        angle=angle[learned],
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(root.name, result["reason"], finish, sensor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.root, args.output)
