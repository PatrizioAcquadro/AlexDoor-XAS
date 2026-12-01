"""Match independent reference trials to the scene actually used for scoring."""

import json
from pathlib import Path

from alexdoor_xas.qualification.expert import qualify_pair


def scoring_condition(directory, asset_id):
    directory = Path(directory)
    runtime = json.loads((directory / "runtime.json").read_text())
    dynamics = json.loads((directory / "active-dynamics.json").read_text())
    # Host names, cache paths and GPU model may differ across a matched pair.
    return dict(
        asset_id=asset_id,
        runtime={k: v for k, v in runtime.items() if k not in ("urdf", "device", "setup_path")},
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
        or not r.get("stabilized")
        for r in reports
    ):
        raise ValueError("Incomplete independent reference trial")
    conditions = [scoring_condition(p, r["asset_id"]) for p, r in zip(trials, reports, strict=True)]
    if conditions[0] != conditions[1]:
        raise ValueError("Reference trial conditions differ")
    return dict(
        **qualify_pair(reports),
        asset_id=reports[0]["asset_id"],
        criteria_unchanged=True,
        scoring_condition=conditions[0],
        reference_trials=[str(p) for p in trials],
    )
