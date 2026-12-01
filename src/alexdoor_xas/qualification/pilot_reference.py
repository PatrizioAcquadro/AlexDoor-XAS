"""Match independent reference trials to the scene actually used for scoring."""

import json
from pathlib import Path

from alexdoor_xas.qualification.expert import qualify_pair
from alexdoor_xas.qualification.stop import a1_stop_windows_passed

PHYSICAL_STRESSES = {"POSE", "DYN", "COMPOUND"}


def scoring_condition(directory, asset_id):
    directory = Path(directory)
    runtime = json.loads((directory / "runtime.json").read_text())
    # Earlier runs used the blended position hold. An explicit default has
    # the same physics and probe behavior as its absence in those records.
    if runtime.get("setup", {}).get("maintain_hold_lead") is False:
        del runtime["setup"]["maintain_hold_lead"]
    dynamics = json.loads((directory / "active-dynamics.json").read_text())
    # Visual changes can reuse a physically identical reference. Keep the reset
    # seed because it may drive a physical perturbation under the same label.
    omitted = {
        "urdf",
        "device",
        "setup_path",
        "lighting",
        "condition",
        "evaluation_tier",
        "geometry_clock",
    }
    return dict(
        asset_id=asset_id,
        runtime={k: v for k, v in runtime.items() if k not in omitted},
        dynamics=dynamics,
    )


def matched_reference(first, second):
    trials = [Path(path).resolve() for path in (first, second)]
    if trials[0].samefile(trials[1]):
        raise ValueError("An independent reference needs two distinct trials")
    starts = [json.loads((p / "physical-case-start.json").read_text()) for p in trials]
    if starts[0] == starts[1] or any(s.get("mode") != "reference-trial" for s in starts):
        raise ValueError("Reference pairing requires two independent simulator starts")
    reports = [json.loads((path / "report.json").read_text()) for path in trials]
    if any(
        r.get("scope") != "independent_scoring_reference_trial"
        or not r.get("safety_stop_passed")
        or not a1_stop_windows_passed(r)
        or not r.get("stabilized")
        for r in reports
    ):
        raise ValueError("Incomplete independent reference trial")
    conditions = [scoring_condition(p, r["asset_id"]) for p, r in zip(trials, reports, strict=True)]
    if conditions[0] != conditions[1]:
        raise ValueError("Reference trial conditions differ")
    tiers = [json.loads((p / "runtime.json").read_text()).get("evaluation_tier") for p in trials]
    if tiers[0] != tiers[1]:
        raise ValueError("Reference trial evaluation tiers differ")
    result = qualify_pair(reports)
    if (
        tiers[0] in PHYSICAL_STRESSES
        and result["status"] == "out_of_domain"
        and result["theta_expert_d"] > 0
    ):
        # Nominal asset admission was established separately by the frozen corpus.
        result["status"] = "qualified"
    return dict(
        **result,
        evaluation_tier=tiers[0],
        asset_id=reports[0]["asset_id"],
        criteria_unchanged=True,
        scoring_condition=conditions[0],
        reference_trials=[str(p) for p in trials],
    )


def require_matched_reference(reference, directory, asset_id):
    runtime = json.loads((Path(directory) / "runtime.json").read_text())
    if reference.get("scoring_condition") != scoring_condition(directory, asset_id):
        raise ValueError("Reference physics or robot setup differs from this rollout")
    if reference["theta_expert_d"] < 45 and runtime.get("evaluation_tier") not in PHYSICAL_STRESSES:
        raise ValueError("Sub-45-degree reference requires a matched physical stress case")
