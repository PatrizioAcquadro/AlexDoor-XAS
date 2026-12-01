"""Freeze and verify the seven-door temporal A1 evaluation before sealed execution."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from alexdoor_xas.qualification.contracts import sha256_file
from alexdoor_xas.qualification.stop import a1_stop_windows_passed

TIERS = {"ID", "GEO", "POSE", "LIGHT", "DYN", "COMPOUND"}
BACKENDS = {"newton_steel_native", "isaacsim_physx"}


def conditions_digest(protocol):
    config = {k: v for k, v in protocol.items() if k != "frozen_temporal_a1"}
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_panel(cases, doors):
    splits = {row["asset_id"]: row["split"] for row in doors}
    groups = defaultdict(list)
    keys = set()
    for c in cases:
        asset, name, tier = c["asset_id"], c["condition"], c["tier"]
        if not name or name in (".", "..") or Path(name).name != name or (asset, name) in keys:
            raise ValueError("Require distinct named door conditions")
        keys.add((asset, name))
        split = splits[asset]
        if (
            tier not in TIERS
            or c["split"] != split
            or ((tier in ("GEO", "COMPOUND")) != (split == "test"))
        ):
            raise ValueError("Evaluation tier differs from the frozen corpus split")
        if tier == "ID" and split != "train":
            raise ValueError("ID evaluates training identities")
        if type(c["seed"]) is not int or c["seed"] < 0:
            raise ValueError("Invalid reset seed")
        xy = np.asarray(c.get("door_translation_xy_m", (0, 0)), dtype=float)
        light = float(c.get("lighting_scale", 1))
        mass = float(c.get("door_mass_scale", 1.0))
        damping = c.get("door_hinge_damping")
        if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(light) or light <= 0:
            raise ValueError("Invalid door translation or lighting")
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Invalid door density scale")
        if damping is not None and (not np.isfinite(damping) or damping < 0):
            raise ValueError("Invalid hinge damping")
        # A new name or RNG seed alone is not a new physical/visual condition
        # for the deterministic ACT and simulator reset used here.
        groups[asset, tier].append((tuple(xy), light, mass, damping))
    sealed = {asset for asset, split in splits.items() if split == "test"}
    if len(sealed) != 7 or {asset for asset, tier in groups if tier == "GEO"} != sealed:
        raise ValueError("GEO must cover all seven sealed doors")
    if {tier for _, tier in groups} != TIERS or {
        asset for asset, tier in groups if tier == "COMPOUND"
    } != sealed:
        raise ValueError("Freeze ID, GEO and stress coverage together")
    if any(len(v) != 20 or len(set(v)) != 20 for v in groups.values()):
        raise ValueError("Require 20 distinct executed conditions per evaluated door and tier")
    for (_, tier), conditions in groups.items():
        poses, lights, masses, dampings = map(set, zip(*conditions, strict=True))
        if None in dampings and len(dampings) > 1:
            raise ValueError("Specify hinge damping for every member of a varying dynamics group")
        changed = {
            "POSE": len(poses) > 1,
            "LIGHT": len(lights) > 1,
            "DYN": len(masses) > 1 or len(dampings) > 1,
        }
        if (tier in changed and not changed[tier]) or (
            tier == "COMPOUND" and not all(changed.values())
        ):
            raise ValueError(f"{tier} is missing its declared variation")


def recipe_inputs(path, root):
    from alexdoor_xas.perception.provider import load_recipe

    spec = json.loads(Path(path).read_text())
    if spec.get("stop_duration_s", 0) < 2 or spec.get("stop_diagnostic_continuation_s", 0) < 4:
        raise ValueError("Frozen A1 evaluation requires both continuing-physics stop windows")
    geometry = load_recipe(spec["geometry_recipe"], root)
    model_root = Path(spec["perception_models"])
    return dict(
        operational=sha256_file(path),
        geometry=hashlib.sha256(geometry.recipe_json.encode()).hexdigest(),
        calibrations={
            key: sha256_file(spec[key])
            for key in ("load_calibration", "interface_calibration", "qualification_decision")
            if key in spec
        },
        workspace=[sha256_file(p) for p in spec["workspace_recordings"]],
        background=[
            [sha256_file(p["path"] if isinstance(p, dict) else p) for p in group]
            for group in spec.get("background_recording_groups") or ()
        ],
        perception_files={
            name: sha256_file(model_root / name)
            for name in (
                "sam3/sam3.pt",
                "sam3/bpe_simple_vocab_16e6.txt.gz",
                "point2pose/checkpoints/causal_bootstapir_checkpoint.pt",
                "point2pose/torch/hub/checkpoints/superpoint_v1.pth",
                "point2pose/upstream/configs/ycbinisaac/eccv_final.yaml",
            )
        },
        execution_code=hashlib.sha256(
            json.dumps(
                {
                    str(p.relative_to(root)): sha256_file(p)
                    for p in [
                        Path(root) / "scripts/pilot_physics.py",
                        *sorted((Path(root) / "src/alexdoor_xas").rglob("*.py")),
                    ]
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    )


def development_settings(protocol, setup, operational, backend, root):
    return dict(
        backend=backend,
        setup_sha256=sha256_file(setup),
        sensing=recipe_inputs(operational, root),
        inference_seed=protocol["inference_seed"],
        rollout_max_ticks=protocol["rollout_max_ticks"],
    )


def freeze_a1_panel(protocol, doors, checkpoint, setup, operational, backend, root, selection):
    if backend not in BACKENDS or "frozen_temporal_a1" in protocol:
        raise ValueError("Expected an unfrozen protocol and a supported camera backend")
    validate_panel(protocol["evaluation_panel"], doors)
    digest = sha256_file(checkpoint)
    settings = development_settings(protocol, setup, operational, backend, root)
    if (
        selection.get("selected_checkpoint_sha256") != digest
        or selection.get("settings") != settings
    ):
        raise ValueError("Deployment checkpoint or settings differ from development selection")
    return dict(
        protocol,
        frozen_temporal_a1=dict(
            conditions_sha256=conditions_digest(protocol),
            checkpoint_sha256=digest,
            setup_sha256=settings["setup_sha256"],
            sensing=settings["sensing"],
            backend=backend,
        ),
    )


def verify_frozen_run(protocol, args, backend, root):
    record = protocol["frozen_temporal_a1"]
    if args.mode not in ("reference-trial", "rollout") or (
        args.mode == "rollout"
        and (
            not args.temporal_act
            or not args.expert_reference
            or args.family != "act"
            or args.intermediate_state
            or args.reference_recording
            or args.reference_prefix_recording
            or not args.checkpoint
            or sha256_file(args.checkpoint) != record["checkpoint_sha256"]
        )
    ):
        raise ValueError(
            "A frozen A1 panel admits only independent references and its deployed ACT"
        )
    if (
        conditions_digest(protocol) != record["conditions_sha256"]
        or backend != record["backend"]
        or not args.setup
        or sha256_file(args.setup) != record["setup_sha256"]
        or recipe_inputs(args.operational_recipe, root) != record["sensing"]
    ):
        raise ValueError("Frozen evaluation conditions, backend, setup or sensing differ")


def summarize_panel(protocol, results):
    from scipy.stats import binomtest

    frozen = protocol["frozen_temporal_a1"]
    if conditions_digest(protocol) != frozen["conditions_sha256"]:
        raise ValueError("Panel changed after freeze")
    counts = defaultdict(Counter)
    trials = []
    for case in protocol["evaluation_panel"]:
        asset, name, tier = (case[k] for k in ("asset_id", "condition", "tier"))
        path = Path(results) / asset / name
        group = counts[tier, asset]
        group["planned"] += 1
        row = dict(asset_id=asset, condition=name, tier=tier, path=str(path))
        trials.append(row)
        if not (path / "report.json").is_file():
            row["outcome"] = "interrupted" if (path / "failure.json").exists() else "unreported"
            group[row["outcome"]] += 1
            continue
        receipt = json.loads((path / "frozen-case.json").read_text())
        if receipt != dict(mode="rollout", case=case, freeze=frozen):
            raise ValueError(f"Attempt differs from frozen case: {path}")
        report = json.loads((path / "report.json").read_text())
        score = report.get("physical_evaluation")
        if not (
            report.get("full_task_eligible")
            and report.get("recording_complete")
            and report.get("scope") == "operational_rollout_attempt_no_admission_bypass"
            and isinstance(score, dict)
            and not report.get("reference_commands")
        ):
            row["outcome"] = "unscorable"
            group[row["outcome"]] += 1
            continue
        group["evaluated"] += 1
        stops_passed = bool(report["safety_stop_passed"] and a1_stop_windows_passed(report))
        reason = report["runner"]["reason"]
        success = bool(
            report["passed"]
            and score["task_success"]
            and reason == "observed_task_complete"
            and stops_passed
        )
        group["success"] += int(success)
        milestones = (
            ("dispatch", report["policy_commands"] > 0),
            ("controlled_contact", score["controlled_opening_deg"] > 0),
            ("opening", score["controlled_fraction_of_expert"] >= 0.8),
            ("hold", score["hold_valid"]),
            ("withdrawal", score["released"]),
            ("stabilization", score["stabilized"]),
            ("stop", stops_passed),
        )
        row.update(
            outcome="success" if success else "failed",
            termination=reason,
            first_unmet=next((k for k, v in milestones if not v), None),
            physical_violations=score["physical_violations"],
            contact_losses=score["contact_losses"],
            controlled_opening_deg=score["controlled_opening_deg"],
            peak_force_n=score["peak_native_force_n"],
            stop_passed=stops_passed,
            gpu_hours=report["wall_s"] / 3600,
        )
        group["with_physical_violations"] += bool(score["physical_violations"])
        timeout = reason == "time_budget" or "timeout" in reason or "horizon" in reason
        group["timeouts"] += timeout
        group["failed_stop_checks"] += not stops_passed
        group["zero_command_refusals"] += report["policy_commands"] == 0 and not timeout
        group["gpu_hours_with_report"] += row["gpu_hours"]
    tiers = {}
    for (tier, door), c in counts.items():
        n, k = c["evaluated"], c["success"]
        ci = binomtest(k, n).proportion_ci(method="wilson") if n else None
        item = dict(
            c, success=k, evaluated=n, evaluated_interval95=[ci.low, ci.high] if ci else None
        )
        tiers.setdefault(tier, {"doors": {}})["doors"][door] = item
    for result in tiers.values():
        doors = list(result["doors"].values())
        result["door_balanced_success"] = (
            float(np.mean([d["success"] / d["evaluated"] for d in doors]))
            if all(d["evaluated"] == d["planned"] for d in doors)
            else None
        )
    return dict(tiers=tiers, trials=trials)
