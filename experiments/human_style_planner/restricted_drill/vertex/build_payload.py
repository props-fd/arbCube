"""Build the Vertex training input from the repository's original drill and data."""

import argparse
import gzip
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent


def build(drill, output):
    sources = {
        "worker.py": HERE / "worker.py",
        "train.py": drill / "train.py",
        "frozen.json": drill / "results" / "frozen.json",
    }
    for name in ("strata.json", "train.npz", "validation.npz", "test.npz"):
        sources[f"dataset/{name}"] = drill / "dataset" / name
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.resolve() == output.resolve():
            raise ValueError(f"Output would overwrite an input: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        path = Path(temp.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=temp, mtime=0) as compressed:
                with tarfile.open(mode="w", fileobj=compressed) as archive:
                    for name, source in sorted(sources.items()):
                        info = tarfile.TarInfo(name)
                        info.size = source.stat().st_size
                        with source.open("rb") as contents:
                            archive.addfile(info, contents)
            temp.flush()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drill-dir", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.drill_dir, args.out)
