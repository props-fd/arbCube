"""Install the pinned public reference solver into a local ignored cache."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCE_SHA = "cf725edeb4e67e8d736fdc7322e77c893400fbd4d9453fb9bf15adc32fd551c9"
URL = "https://www.plunk.org/~hatch/MagicCubeNdSolve/MagicCubeNdSolve.java"


def prepare():
    cache = HERE / "cache"
    cache.mkdir(exist_ok=True)
    source = cache / "MagicCubeNdSolve.java"
    if not source.exists():
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
            raise ValueError("downloaded source digest mismatch")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
            f.write(data)
        Path(f.name).replace(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("cached source digest mismatch")
    subprocess.run(
        ["javac", "-encoding", "UTF-8", "-d", str(cache), str(source), str(HERE / "Solver.java")],
        check=True,
    )


if __name__ == "__main__":
    prepare()
