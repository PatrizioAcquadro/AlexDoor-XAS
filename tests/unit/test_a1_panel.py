"""Prospective evaluation mechanics on synthetic case names and observations."""

import json
from types import SimpleNamespace

import pytest

from alexdoor_xas.qualification import a1_panel as panel


def cases_and_doors():
    doors = [dict(asset_id="seen", split="train")] + [
        dict(asset_id=f"unseen-{i}", split="test") for i in range(7)
    ]
    cases = []
    for door in doors:
        for tier in (
            ("GEO", "COMPOUND") if door["split"] == "test" else ("ID", "LIGHT", "POSE", "DYN")
        ):
            for i in range(20):
                c = dict(door, condition=f"{tier}-{i}", tier=tier, seed=i)
                if tier in ("POSE", "COMPOUND"):
                    c["door_translation_xy_m"] = [i / 1000, 0]
                if tier in ("ID", "GEO", "LIGHT", "COMPOUND"):
                    c["lighting_scale"] = 0.9 + i / 100
                if tier in ("DYN", "COMPOUND"):
                    c["door_mass_scale"] = 1 + i / 100
                cases.append(c)
    return cases, doors


def test_distinct_physical_conditions_and_all_unseen_identities():
    cases, doors = cases_and_doors()
    panel.validate_panel(cases, doors)
    with pytest.raises(ValueError, match="20 distinct"):
        panel.validate_panel(cases[1:], doors)
    with pytest.raises(ValueError, match="seven sealed"):
        panel.validate_panel([c for c in cases if c["asset_id"] != "unseen-6"], doors)
    with pytest.raises(ValueError, match="declared variation"):
        panel.validate_panel(
            [dict(c, door_mass_scale=1.0) if c["tier"] == "COMPOUND" else c for c in cases], doors
        )
    cases[1]["lighting_scale"] = cases[0]["lighting_scale"]
    with pytest.raises(ValueError, match="20 distinct"):
        panel.validate_panel(cases, doors)


def test_frozen_execution_rejects_changed_inputs_and_preserves_missing_trials(
    tmp_path, monkeypatch
):
    cases, doors = cases_and_doors()
    model, setup = tmp_path / "weights", tmp_path / "setup"
    model.write_bytes(b"fixture")
    setup.write_text("{}")
    monkeypatch.setattr(panel, "recipe_inputs", lambda *_: {"fixture": True})
    backend = "newton_steel_native"
    draft = dict(evaluation_panel=cases, inference_seed=0, rollout_max_ticks=60)
    selection = dict(
        selected_checkpoint_sha256=panel.sha256_file(model),
        settings=panel.development_settings(draft, setup, None, backend, tmp_path),
    )
    with pytest.raises(ValueError, match="differ from development"):
        panel.freeze_a1_panel(
            draft,
            doors,
            model,
            setup,
            None,
            backend,
            tmp_path,
            dict(selection, selected_checkpoint_sha256=None),
        )
    protocol = panel.freeze_a1_panel(draft, doors, model, setup, None, backend, tmp_path, selection)
    args = SimpleNamespace(
        mode="rollout",
        temporal_act=True,
        expert_reference=True,
        family="act",
        intermediate_state=False,
        reference_recording=False,
        reference_prefix_recording=False,
        checkpoint=model,
        setup=setup,
        operational_recipe=None,
    )
    panel.verify_frozen_run(protocol, args, backend, tmp_path)
    args.mode = "demonstrate"
    with pytest.raises(ValueError, match="only independent"):
        panel.verify_frozen_run(protocol, args, backend, tmp_path)
    args.mode = "rollout"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="only independent"):
        panel.verify_frozen_run(protocol, args, backend, tmp_path)
    case = cases[0]
    attempt = tmp_path / case["asset_id"] / case["condition"]
    attempt.mkdir(parents=True)
    receipt = dict(mode="rollout", case=case, freeze=protocol["frozen_temporal_a1"])
    (attempt / "frozen-case.json").write_text(json.dumps(receipt))
    stop = dict(passed=True, duration_s=2.0)
    report = dict(
        full_task_eligible=True,
        recording_complete=True,
        scope="operational_rollout_attempt_no_admission_bypass",
        runner=dict(reason="time_budget"),
        reference_commands=0,
        policy_commands=0,
        wall_s=3600,
        passed=False,
        safety_stop_passed=True,
        post_stop=stop,
        post_stop_diagnostic=dict(stop, duration_s=4),
        physical_evaluation=dict(
            task_success=False,
            controlled_opening_deg=0,
            controlled_fraction_of_expert=0,
            hold_valid=False,
            released=False,
            stabilized=False,
            physical_violations=[],
            contact_losses=0,
            peak_native_force_n=0,
        ),
    )
    (attempt / "report.json").write_text(json.dumps(report))
    result = panel.summarize_panel(protocol, tmp_path)
    group = result["tiers"]["ID"]["doors"]["seen"]
    assert (group["planned"], group["evaluated"], group["success"], group["unreported"]) == (
        20,
        1,
        0,
        19,
    )
    assert group["timeouts"] == 1 and group["failed_stop_checks"] == 0
    assert group["evaluated_interval95"][0] == 0
    assert result["trials"][0]["first_unmet"] == "dispatch"
    assert result["tiers"]["ID"]["door_balanced_success"] is None
    protocol["evaluation_panel"][0]["seed"] = 77
    with pytest.raises(ValueError, match="changed after freeze"):
        panel.summarize_panel(protocol, tmp_path)


def test_select_development_counts_refusals_and_requires_all_five_six_door_panels(
    tmp_path, monkeypatch
):
    from alexdoor_xas.policies.common import checkpoint
    from alexdoor_xas.qualification.a1_development import select_development
    from alexdoor_xas.recording.sensor_a1 import PURPOSE

    cases = [
        dict(asset_id=f"dev-{i}", split="development", condition="nominal", seed=i)
        for i in range(6)
    ]
    seeds = list(range(5))
    corpus = [*cases, dict(asset_id="training", split="train")]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                records=[
                    dict(asset_id="training", split="train", episode_id="source", purpose=PURPOSE)
                ]
            )
        )
    )
    settings = {"backend": "fixture"}
    candidates = []
    for seed in seeds:
        root = tmp_path / str(seed)
        root.mkdir()
        model = root / "weights"
        model.write_bytes(bytes([seed]))
        (root / "run.json").write_text(json.dumps(dict(seed=seed, training_episode_ids=["source"])))
        candidates.append(dict(checkpoint=str(model), results_root=str(root)))
        for i, case in enumerate(cases):
            folder = root / case["asset_id"] / case["condition"]
            folder.mkdir(parents=True)
            (folder / "development-case.json").write_text(
                json.dumps(
                    dict(case=case, checkpoint_sha256=panel.sha256_file(model), settings=settings)
                )
            )
            passed = seed == 0 or seed == 1 and i > 0
            report = dict(
                scope="operational_rollout_attempt_no_admission_bypass",
                full_task_eligible=True,
                recording_complete=True,
                safety_stop_passed=True,
                reference_commands=0,
                passed=passed,
                runner=dict(reason="observed_task_complete" if passed else "admission_refused"),
                post_stop=dict(passed=True, duration_s=2),
                post_stop_diagnostic=dict(passed=True, duration_s=4),
                physical_evaluation=dict(
                    physical_violations=["force"] if seed == 0 and i == 0 else [],
                    task_success=passed,
                    controlled_fraction_of_expert=0.81 if passed else 0,
                ),
            )
            (folder / "report.json").write_text(json.dumps(report))

    def read_fixture(path, *_):
        return SimpleNamespace(
            meta=dict(training_episode_ids=["source"], training_seed=path.read_bytes()[0]),
            stats=SimpleNamespace(train_episode_ids=["source"]),
        )

    monkeypatch.setattr(checkpoint, "load_checkpoint_payload", read_fixture)
    study = dict(cases=cases, training_seeds=seeds, candidates=candidates)
    result = select_development(study, corpus, manifest, settings)
    assert result["selected_checkpoint_sha256"] == panel.sha256_file(candidates[1]["checkpoint"])
    assert len(result["per_seed"]) == 5 and result["per_seed"][1]["success"] == pytest.approx(5 / 6)
    (tmp_path / "4/dev-0/nominal/report.json").unlink()
    partial = select_development(study, corpus, manifest, settings)
    assert partial["selected_checkpoint_sha256"] is None
    assert partial["candidates"][-1]["missing"] == [["dev-0", "nominal"]]
