"""Export same-clock sensor geometry from the reviewed hosts without copying video."""

import argparse
import json
from pathlib import Path

import numpy as np


def geometry(path):
    samples = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            d = row.get("decision") or {}
            if "patch_from_tool_m" not in d:
                continue
            t = row["time_s"]
            tick = round(t * 60)
            value = d["patch_from_tool_m"] + d["observed_normal"] + d["tool_axis"]
            if abs(t - tick / 60) > 1e-8 or samples.setdefault(tick, value) != value:
                raise ValueError(f"Conflicting sensor time or pose {path} {t}")
    return np.asarray([[i, *v] for i, v in samples.items()], dtype=np.float64).reshape(-1, 10)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("host")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = {}
    for source in json.loads(args.manifest.read_text())["sources"]:
        if Path(source["file"]).parent.name == args.host:
            log = Path(source["path"]).with_name("operational-contact.jsonl")
            data[source["episode"]] = geometry(log) if log.exists() else np.empty((0, 10))
            print(log.parent.name, len(data[source["episode"]]), flush=True)
    np.savez_compressed(args.output, **data)
