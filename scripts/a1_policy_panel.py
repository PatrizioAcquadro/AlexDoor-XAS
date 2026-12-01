#!/usr/bin/env python
"""Select temporal A1 on development doors, freeze deployment and report the sealed panel."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.qualification.a1_development import select_development  # noqa: E402
from alexdoor_xas.qualification.a1_panel import (  # noqa: E402
    BACKENDS,
    development_settings,
    freeze_a1_panel,
    summarize_panel,
)
from alexdoor_xas.qualification.corpus import load_corpus  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    select = commands.add_parser("select")
    select.add_argument("--manifest", type=Path, required=True)
    select.add_argument("--candidates", type=Path, required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--checkpoint", type=Path, required=True)
    freeze.add_argument("--selection", type=Path, required=True)
    for command in (select, freeze):
        command.add_argument("--setup", type=Path, required=True)
        command.add_argument("--operational-recipe", type=Path, required=True)
        command.add_argument("--physics-profile", choices=sorted(BACKENDS), required=True)
    report = commands.add_parser("report")
    report.add_argument("--results-root", type=Path, required=True)
    for command in (select, freeze, report):
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.mode == "report":
        result = summarize_panel(protocol, args.results_root)
    else:
        corpus = load_corpus(REPO / "datasets/doors/b1/corpus.json", REPO)
        common = args.setup, args.operational_recipe, args.physics_profile, REPO
        if args.mode == "select":
            if protocol.get("a1_development_selection") is not True:
                raise ValueError("Use the predeclared A1 development protocol")
            study = dict(
                cases=protocol["evaluation_panel"],
                training_seeds=protocol["training_seeds"],
                candidates=json.loads(args.candidates.read_text()),
            )
            result = select_development(
                study, corpus["doors"], args.manifest, development_settings(protocol, *common)
            )
        else:
            result = freeze_a1_panel(
                protocol,
                corpus["doors"],
                args.checkpoint,
                *common,
                json.loads(args.selection.read_text()),
            )
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
