"""Fetch the pinned, attributed human reconstructions from their static public archive."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen


def main(output):
    meta = json.loads(
        Path(__file__).with_name("public_source_manifest.json").read_text()
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, oid in meta["chunk_git_blobs"].items():
        target = output / name
        if not target.exists():
            url = f"https://raw.githubusercontent.com/Doritozz05/Cubalyze/{meta['snapshot']}/apps/web/public/recon-data/data/{name}"
            for attempt in range(4):
                try:
                    with urlopen(url, timeout=30) as req:
                        data = req.read()
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        else:
            data = target.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest()
        if blob != oid:
            raise ValueError(f"Git blob mismatch in {name}")
        if not target.exists():
            target.write_bytes(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
