"""Select a temporal A1 checkpoint using paired ordinary development rollouts."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from alexdoor_xas.qualification.contracts import sha256_file
from alexdoor_xas.qualification.stop import a1_stop_windows_passed


def score_development(cases, directory, digest, settings):
    doors = defaultdict(list)
    missing = []
    for case in cases:
        asset, name = case["asset_id"], case["condition"]
        path = Path(directory) / asset / name
        if not (path / "report.json").is_file():
            missing.append([asset, name])
            continue
        receipt = json.loads((path / "development-case.json").read_text())
        if receipt != dict(case=case, checkpoint_sha256=digest, settings=settings):
            raise ValueError(f"Unmatched development evaluation at {path}")
        report = json.loads((path / "report.json").read_text())
        score = report.get("physical_evaluation")
        if not (
            report.get("full_task_eligible")
            and report.get("recording_complete")
            and report.get("scope") == "operational_rollout_attempt_no_admission_bypass"
            and report.get("reference_commands") == 0
            and score
        ):
            missing.append([asset, name])
            continue
        stops = report.get("safety_stop_passed") is True and a1_stop_windows_passed(report)
        unsafe = bool(score["physical_violations"]) or not stops
        success = bool(
            report["passed"]
            and score["task_success"]
            and not unsafe
            and report["runner"]["reason"] == "observed_task_complete"
        )
        fraction = score["controlled_fraction_of_expert"]
        if not np.isfinite(fraction) or fraction < 0:
            raise ValueError(f"Invalid controlled opening at {path}")
        doors[asset].append((unsafe, success, fraction))
    rates = {key: np.mean(rows, axis=0).tolist() for key, rows in doors.items()}
    totals = np.mean(list(rates.values()), axis=0).tolist() if rates else [None] * 3
    return dict(
        missing=missing,
        evaluated=sum(map(len, doors.values())),
        per_door={
            k: dict(unsafe=v[0], success=v[1], opening_fraction=v[2]) for k, v in rates.items()
        },
        unsafe=totals[0],
        success=totals[1],
        opening_fraction=totals[2],
    )


def select_development(study, corpus, manifest, settings):
    from alexdoor_xas.policies.act.temporal import FORMAT, validate_training_sources
    from alexdoor_xas.policies.common.checkpoint import load_checkpoint_payload
    from alexdoor_xas.recording.sensor_a1 import PURPOSE

    cases = study["cases"]
    seeds = study["training_seeds"]
    development = {r["asset_id"] for r in corpus if r["split"] == "development"}
    if len(development) != 6 or {c["asset_id"] for c in cases} != development:
        raise ValueError("Require the six development doors")
    if any(
        c["split"] != "development"
        or not c["condition"]
        or c["condition"] in (".", "..")
        or Path(c["condition"]).name != c["condition"]
        for c in cases
    ) or len({(c["asset_id"], c["condition"]) for c in cases}) != len(cases):
        raise ValueError("Invalid development cases")
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(type(s) is not int for s in seeds):
        raise ValueError("Require five distinct declared training seeds")
    records = json.loads(Path(manifest).read_text())["records"]
    splits = {r["asset_id"]: r["split"] for r in corpus}
    if not records or any(
        r.get("purpose") != PURPOSE
        or r["split"] not in ("train", "development")
        or r["split"] != splits[r["asset_id"]]
        for r in records
    ):
        raise ValueError("Expected a manifest of admitted sensor demonstrations")
    train = {r["episode_id"] for r in records if r["split"] == "train"}
    scores = []
    hashes = set()
    for candidate in study["candidates"]:
        path = Path(candidate["checkpoint"])
        run = json.loads((path.parent / "run.json").read_text())
        seed = run["seed"]
        loaded = load_checkpoint_payload(path, FORMAT, "temporal ACT", "cpu")
        members = validate_training_sources(loaded.stats, loaded.meta["training_episode_ids"])
        digest = sha256_file(path)
        if (
            loaded.meta.get("training_seed") != seed
            or seed not in seeds
            or digest in hashes
            or set(members) != train
            or set(run["training_episode_ids"]) != train
        ):
            raise ValueError(
                "Duplicate checkpoint or mismatched training seed or source membership"
            )
        hashes.add(digest)
        scores.append(
            dict(
                seed=seed,
                checkpoint=str(path),
                checkpoint_sha256=digest,
                **score_development(cases, candidate["results_root"], digest, settings),
            )
        )
    if {r["seed"] for r in scores} != set(seeds):
        raise ValueError("Missing a declared seed")
    selected = None
    per_seed = {}
    if all(not r["missing"] for r in scores):
        # Preserve declared candidate order for exact ties. Every refusal counts.
        def ranking(r):
            return r["unsafe"], -r["success"], -r["opening_fraction"]

        for seed in seeds:
            best = min((r for r in scores if r["seed"] == seed), key=ranking)
            per_seed[seed] = {
                k: best[k] for k in ("checkpoint_sha256", "unsafe", "success", "opening_fraction")
            }
        best = min(per_seed.values(), key=ranking)
        if best["unsafe"] == 0 and best["success"] > 0:
            selected = best["checkpoint_sha256"]
    return dict(
        training_seeds=seeds,
        settings=settings,
        cases=cases,
        candidates=scores,
        per_seed=per_seed,
        selected_checkpoint_sha256=selected,
    )
