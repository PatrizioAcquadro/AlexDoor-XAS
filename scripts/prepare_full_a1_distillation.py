"""Export whole, successful autonomous training-door runs separately from expert labels."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.dataset.full_a1 import DOORS, DT, inspection_depth

if __package__:
    from .extract_full_a1_geometry import geometry
else:
    from extract_full_a1_geometry import geometry

# These recordings are the original two rows in the matched comparison.
COMPARATORS = {"blackwell-d1-dim-mixed-approach-01", "elab1-d2-dim-mixed-approach-01"}


def admitted(meta, report):
    physical = report["physical_evaluation"]
    finish = report["coasting_finish"]
    return (
        meta["episode_id"] not in COMPARATORS
        and meta["asset_id"] in DOORS
        and meta["split"] == "train"
        and meta["purpose"] == "learned_rollout_evaluation"
        and meta["action_space"] == "A1_joint_delta"
        and meta["physics_profile"] == "newton_steel_native"
        and meta["geometry_clock"] == "synchronous_simulation"
        and meta["full_task_eligible"]
        and not meta["intermediate_state"]
        and not meta.get("reference_prefix_commands")
        and not report["sensor_teacher"]
        and not report["reference_commands"]
        and not report["reference_prefix_commands"]
        and not physical["reference_commands"]
        and not physical["physical_violations"]
        and report["runner"]["reason"] == "observed_task_complete"
        and all(finish[k] for k in ("physical", "sensor_complete", "passed"))
        and all(report[k]["passed"] for k in ("post_stop", "post_stop_diagnostic"))
        and abs(meta["control_dt"] - DT) < 1e-9
    )


def export(folder, output):
    report = json.loads((folder / "report.json").read_text())
    with h5py.File(folder / "rollout.hdf5") as f:
        meta = json.loads(f["metadata"].attrs["episode"])
        if (
            not f.attrs["complete"]
            or folder.name != meta["episode_id"]
            or not admitted(meta, report)
        ):
            raise ValueError("Not an independent completed autonomous training episode")
        c, u = f["control"], f["commands"]
        learned = u["learned"][:].astype(bool)
        first = int(learned.argmax())
        if (
            not first
            or not learned[first:].all()
            or not np.array_equal(learned, u["kind"][:])
            or learned.sum() != report["physical_evaluation"]["learned_commands"]
            or len(np.unique(c["generation"][:])) != 1
        ):
            raise ValueError("Mixed-control or discontinuous episode")
        t = c["time_s"][:]
        np.testing.assert_allclose(t, np.arange(len(t)) * DT, rtol=0, atol=1e-8)
        np.testing.assert_allclose(t[:-1], u["time_s"][:], rtol=0, atol=1e-8)
        idx = [meta["joint_names"].index(j) for j in ARM_JOINTS]
        q, dq = c["joint_position"][:-1, :7], c["joint_velocity"][:-1, :7]
        np.testing.assert_allclose(q, c["robot_joint_position"][:-1][:, idx], atol=1e-7, rtol=0)
        target = u["joint_target"][:][:, idx]
        static = meta["observation_config"]["static_time_s"]
        i = np.flatnonzero(np.abs(f["captures/time_s"][:] - static) < 1e-8).item()
        if static > t[first]:
            raise ValueError("Future inspection")
        depth = inspection_depth(f["captures/depth_m"][i], f["captures/valid_depth"][i])
        pose = geometry(folder / "operational-contact.jsonl")
        pose = pose[(pose[:, 0] >= first) & (pose[:, 0] < len(learned))]
        np.testing.assert_array_equal(pose[:, 0], np.flatnonzero(learned))
        if not all(np.isfinite(x).all() for x in (q, dq, target, depth, pose)):
            raise ValueError("Invalid data")
        np.savez_compressed(
            output / f"{folder.name}.npz",
            q=q,
            dq=dq,
            target=target,
            depth=depth,
            first=first,
            pose=pose[:, 1:],
            asset=meta["asset_id"],
            robot=json.dumps(meta["robot_asset"], sort_keys=True),
        )
        print(folder.name, DOORS[meta["asset_id"]], learned.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for line in args.inventory.read_text().splitlines():
        name = line.split()[0]
        if name not in COMPARATORS:
            try:
                export(args.root / name, args.output)
            except (ValueError, KeyError, OSError, AssertionError) as e:
                print(name, "excluded", str(e)[:180], flush=True)
