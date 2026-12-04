#!/usr/bin/env python
"""Prepare admitted sensor-driven demonstrations and index their causal ACT windows."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.dataset.temporal import prepare_temporal  # noqa: E402
from alexdoor_xas.policies.act.temporal_training import build_training_index  # noqa: E402
from alexdoor_xas.policies.temporal import TemporalConfig  # noqa: E402
from alexdoor_xas.qualification.corpus import load_corpus  # noqa: E402
from alexdoor_xas.recording.sensor_a1 import review_demonstration  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--approach-only",
        action="store_true",
        help="Prepare verified teacher approaches, including corrections before contact",
    )
    scope.add_argument(
        "--supported-push-only",
        action="store_true",
        help="Prepare teacher push commands followed by sustained loaded door opening",
    )
    scope.add_argument(
        "--allow-corrections",
        action="store_true",
        help="Also admit only the teacher suffix of a completed train-door takeover",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = load_corpus(REPO / "datasets/doors/b1/corpus.json", REPO)
    doors = {row["asset_id"]: row for row in corpus["doors"]}
    handoff = dict(all_usable_train=[], new_development=[])
    seen = set()
    with (args.output / "review.jsonl").open("x") as log:
        for path in args.attempts:
            try:
                meta, mask = review_demonstration(
                    path,
                    allow_corrections=args.allow_corrections,
                    approach_only=args.approach_only,
                    push_only=args.supported_push_only,
                )
                identity = meta["episode_id"]
                door = doors[meta["asset_id"]]
                if (
                    door["split"] != meta["split"]
                    or identity in seen
                    or Path(identity).name != identity
                ):
                    raise ValueError("Invalid source identity or frozen family split")
            except (OSError, KeyError, ValueError) as error:
                print(
                    json.dumps(dict(attempt=str(path), admitted=False, reason=str(error))),
                    file=log,
                    flush=True,
                )
                continue
            seen.add(identity)
            destination = (args.output / f"{identity}.hdf5").resolve()
            prepare_temporal(
                path / "rollout.hdf5",
                destination,
                TemporalConfig(**meta["observation_config"]),
                eligible=mask,
                image_compression="lzf",
            )
            group = "all_usable_train" if meta["split"] == "train" else "new_development"
            entry = dict(prepared=str(destination), source_group=door["family"])
            if args.approach_only:
                entry["supervision_scope"] = "approach_to_contact"
            elif args.supported_push_only:
                entry["supervision_scope"] = "supported_push"
            handoff[group].append(entry)
            print(
                json.dumps(
                    dict(
                        attempt=str(path),
                        purpose=meta["purpose"],
                        supervision_scope=entry.get(
                            "supervision_scope", "complete_cycle_or_correction"
                        ),
                        admitted=True,
                        commands=int(mask.sum()),
                    )
                ),
                file=log,
                flush=True,
            )
    source = args.output / "handoff.json"
    source.write_text(json.dumps(handoff, indent=2) + "\n")
    if not seen:
        raise SystemExit("No qualified sensor demonstrations; see review.jsonl")
    build_training_index(source, args.output / "manifest.json")


if __name__ == "__main__":
    main()
