"""Export same-clock sensor geometry from the reviewed hosts without copying video."""

import argparse
import json
from pathlib import Path

import numpy as np

from alexdoor_xas.dataset.full_a1 import sensor_geometry as geometry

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
