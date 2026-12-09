"""Review original A1 recordings in place. Export compact numeric streams, never RGB-D copies."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexdoor_xas.assets.purdue import ARM_JOINTS  # noqa: E402
from alexdoor_xas.dataset.full_a1 import DOORS, DT, inspection_depth  # noqa: E402
from alexdoor_xas.recording.b1 import PHASES  # noqa: E402
from alexdoor_xas.recording.quality import teacher_eligibility  # noqa: E402
from alexdoor_xas.recording.sensor_a1 import PURPOSE, TAKEOVER, review_demonstration  # noqa: E402


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y, atol=1e-9):
    require(
        x.shape == y.shape and np.allclose(x, y, atol=atol, rtol=0),
        "Inconsistent clocks or A1 labels",
    )


def sensor_mask(folder, purpose):
    reasons = []
    for scope, options in (
        ("cycle" if purpose == PURPOSE else "suffix", {"allow_corrections": True}),
        ("approach", {"approach_only": True}),
        ("push", {"push_only": True}),
    ):
        try:
            _, valid = review_demonstration(folder, **options)
        except (OSError, ValueError, KeyError) as exc:
            reasons.append(str(exc))
            continue
        if scope in ("cycle", "suffix"):
            return valid, scope
        if scope == "approach":
            try:
                _, push = review_demonstration(folder, push_only=True)
                return valid | push, "approach+push"
            except (OSError, ValueError, KeyError):
                pass
        return valid, scope
    raise ValueError(" | ".join(dict.fromkeys(reasons)))


def extract(path, prepared, output, row):
    with h5py.File(path) as f:
        meta = json.loads(f["metadata"].attrs["episode"])
        name, asset = meta["episode_id"], meta["asset_id"]
        require(meta["split"] == "train" and asset in DOORS, "Outside D1/D2 training")
        native = prepared is not None
        c, u, image = f["control"], f["commands"], f["captures"]
        stage = f["evaluator/phase" if native else "commands/stage"][:]
        row.update(
            episode=name,
            door=DOORS[asset],
            asset=asset,
            robot=meta["robot_asset"],
            recorded=np.bincount(stage[stage >= 0], minlength=len(PHASES)).tolist(),
            unstaged=int((stage < 0).sum()),
        )
        if native:
            require(
                tuple(meta["phase_names"]) == PHASES
                and f.attrs["schema"] == "b1.temporal-recording.v1",
                "Unknown phase or recording contract",
            )
            with h5py.File(prepared) as p:
                require(
                    json.loads(p.attrs["episode"])["episode_id"] == name, "Wrong prepared source"
                )
                mask = p["actions/eligible"][:] & teacher_eligibility(f)
                prior = p["actions/delta"][:]
                same(p["actions/time"][:], u["dispatch_s"][:])
            scope = (
                "native_partial"
                if meta.get("subtask") or not meta["observation_config"]["static_time_s"]
                else "native_cycle"
            )
            t = c["acquired"][:]
            same(c["available"][:], t)
            for key in ("state_acquired_s", "dispatch_s", "applied_s"):
                same(u[key][:], t[:-1])
            require(
                u["accepted"][:].all() and c["q_valid"][:].all() and c["dq_valid"][:].all(),
                "Invalid native history",
            )
            require((u["generation"][:] == c["generation"][0]).all(), "Cross-reset command")
            target = u["applied_target"][:]
            names, full = meta["full_joint_names"], "full_joint_position"
        else:
            mask, scope = sensor_mask(path.parent, meta["purpose"])
            require(not u["learned"][:][mask].any(), "Learner in targets")
            names, full = meta["joint_names"], "robot_joint_position"
            target = u["joint_target"][:][:, [names.index(j) for j in ARM_JOINTS]]
            t = c["time_s"][:]
            same(u["time_s"][:], t[:-1])
        require(
            len(np.unique(c["generation"][:])) == 1 and abs(meta["control_dt"] - DT) < 1e-9,
            "Generation or period",
        )
        same(np.diff(t), np.full(len(stage), DT))
        q, dq = c["joint_position"][:-1, :7], c["joint_velocity"][:-1, :7]
        measured = c[full][:-1][:, [names.index(j) for j in ARM_JOINTS]]
        same(q, measured, 1e-7)
        require(target.shape == q.shape == (len(stage), 7), "Expected seven arm joints")
        delta = target - q
        same(delta, target - measured, 1e-7)
        if native:
            same(u["q_before"][:], q, 1e-7)
            same(delta, prior, 1e-7)
        cfg = meta["observation_config"]
        static = cfg["static_time_s"]
        captures = image["acquired" if native else "time_s"][:]
        idx = np.searchsorted(captures, static - 1e-9)
        require(
            idx < len(captures) and abs(captures[idx] - static) < 1e-9, "Missing inspection image"
        )
        if native:
            require(
                image["available"][idx] <= static + 1e-9
                and image["generation"][idx] == c["generation"][0],
                "Late or stale inspection",
            )
        depth = inspection_depth(image["depth_m"][idx], image["valid_depth"][idx])
        mask &= (stage != PHASES.index("inspect")) & (t[:-1] >= static + cfg["warmup_s"] - 1e-9)
        mask[0] = False
        require(np.isin(stage[mask], np.arange(len(PHASES))).all(), "Unknown teacher phase")
        require(
            mask.any() and all(np.isfinite(x).all() for x in (q, dq, delta, depth)),
            "No finite supervision",
        )
        row.update(
            scope=scope,
            eligible=np.bincount(stage[mask], minlength=len(PHASES)).tolist(),
            file=f"{row['index']}.npz",
        )
        np.savez(
            output / row["file"],
            q=q,
            dq=dq,
            target=target,
            delta=delta,
            depth=depth,
            mask=mask,
            stage=stage,
        )


def local(path):
    return ROOT / "outputs" / str(path).split("outputs/")[-1]


def historical():
    evidence = ROOT / "outputs/evidence"
    base = evidence / "act-a1-first-completion-20261022/base-sources-qualified-20261023.json"
    parents = json.loads((evidence / "act-a1-diverse-20261019/handoff.json").read_text())
    origins = {r["episode_id"]: r.get("derived_from") for r in parents["all_usable_train"]}
    for r in json.loads(base.read_text())["records"]:
        if r["split"] == "train" and r["asset_id"] in DOORS:
            p = local(r["path"])
            with h5py.File(p) as f:
                yield local(f.attrs["source"]), p, origins.get(r["episode_id"])
    matrix = json.loads((evidence / "act-a1-complete-cycle-20261026/matrix.json").read_text())
    for cell in matrix["cells"]:
        if cell["asset_id"] in DOORS and cell["status"] == "qualified_new":
            r = cell["actual"]
            yield local(r["raw"]), local(r["prepared"]), None


def sources(args):
    if args.historical:
        yield from historical()
    for root in args.roots:
        for path in sorted(root.rglob("rollout.hdf5")):
            report = path.with_name("report.json")
            if report.is_file() and json.loads(report.read_text()).get("scope") in (
                PURPOSE,
                TAKEOVER,
            ):
                yield path, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "audit.jsonl").open("x") as log:
        for i, (path, prepared, parent) in enumerate(sources(args)):
            row = dict(index=i, path=str(path), parent=parent)
            try:
                extract(path, prepared, args.output, row)
            except (ValueError, OSError, KeyError, IndexError) as error:
                row["excluded"] = str(error)
            print(json.dumps(row), file=log, flush=True)
