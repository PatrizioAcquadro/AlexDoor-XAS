#!/usr/bin/env python
"""Bind a development-selected A1 checkpoint to a prospective panel or score that panel."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.qualification.a1_panel import (  # noqa: E402
    BACKENDS,
    freeze_a1_panel,
    summarize_panel,
)
from alexdoor_xas.qualification.corpus import load_corpus  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--checkpoint", type=Path, required=True)
    freeze.add_argument("--setup", type=Path, required=True)
    freeze.add_argument("--operational-recipe", type=Path, required=True)
    freeze.add_argument("--physics-profile", choices=sorted(BACKENDS), required=True)
    report = commands.add_parser("report")
    report.add_argument("--results-root", type=Path, required=True)
    for command in (freeze, report):
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.mode == "freeze":
        corpus = load_corpus(REPO / "datasets/doors/b1/corpus.json", REPO)
        result = freeze_a1_panel(
            protocol,
            corpus["doors"],
            args.checkpoint,
            args.setup,
            args.operational_recipe,
            args.physics_profile,
            REPO,
        )
    else:
        result = summarize_panel(protocol, args.results_root)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
