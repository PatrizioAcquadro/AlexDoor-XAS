#!/usr/bin/env python
"""Pair two independent normal-start reference runs for passive A1 scoring."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alexdoor_xas.qualification.pilot_reference import matched_reference  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    record = matched_reference(args.first, args.second)
    with args.output.open("x") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    return 0 if record["status"] == "qualified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
