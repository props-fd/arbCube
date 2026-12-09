"""Generate a local, single-worker Vertex AI CustomJob spec for the cube drill.

Generating the config reads a local tarball and writes one JSON file. Submit it
separately to Vertex AI in us-central1 after verifying the education grant.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import re
import tarfile


IMAGE = ("us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310"
         "@sha256:db53e742b58d126fae7ca6fdb62997d71acdb1e0d13df5e267fa633f9c2fc40f")
FILES = (
    "dataset/strata.json", "dataset/test.npz", "dataset/train.npz",
    "dataset/validation.npz", "frozen.json", "train.py", "worker.py",
)


def unpack(archive, expected_files, dest=None):
    import shutil
    import tarfile
    found = set()
    total = 0
    with tarfile.open(archive, "r:gz") as tar:
        for entry in tar:
            if entry.name == "dataset" and entry.isdir():
                continue
            if entry.name not in expected_files or entry.name in found or not entry.isfile():
                raise ValueError("Unexpected archive member: " + entry.name)
            total += entry.size
            if total > 32 * 1024 * 1024:
                raise ValueError("Payload exceeds decompressed size limit")
            found.add(entry.name)
            if dest is not None:
                target = dest / entry.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
    if found != set(expected_files):
        raise ValueError("Missing payload files: " + str(set(expected_files) - found))


def run_worker(bucket_name, digest, expected_files):
    import hashlib
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import threading
    import traceback
    from google.cloud import storage

    bucket = storage.Client().bucket(bucket_name)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        result = root / "result"
        result.mkdir()
        log = result / "worker.log"
        with log.open("w", buffering=1) as stream:
            def record(line):
                print(line, end="", flush=True)
                stream.write(line)
            try:
                archive = root / "payload.tar.gz"
                bucket.blob("input/payload.tar.gz").download_to_filename(str(archive))
                if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                    raise ValueError("Downloaded payload SHA256 mismatch")
                unpack(archive, expected_files, root)
                record("VERIFIED_PAYLOAD_SHA256 " + digest + "\n")
                with subprocess.Popen([sys.executable, "-u", str(root/"worker.py"), "--out", str(result)],
                                      cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1) as worker:
                    timer = threading.Timer(1080, worker.kill)
                    timer.start()
                    try:
                        for line in worker.stdout:
                            record(line)
                        if worker.wait() != 0:
                            raise RuntimeError("Worker exited with code " + str(worker.returncode))
                    finally:
                        timer.cancel()
            except BaseException:
                record(traceback.format_exc())
                raise
            finally:
                stream.flush()
                for path in sorted(result.iterdir(), key=lambda p: (p != log, p.name)):
                    if path.is_file() and not path.is_symlink():
                        bucket.blob("result/" + path.name).upload_from_filename(str(path))
                        print("UPLOADED", path.name, flush=True)
        print("VERTEX_WORKER_COMPLETE", flush=True)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--bucket", required=True, help="Bare name of the staging bucket")
    arg.add_argument("--payload", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    opts = arg.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", opts.bucket):
        arg.error("Use a 3 to 63 character lowercase bucket name without dots")
    unpack(opts.payload, FILES)
    digest = hashlib.sha256(opts.payload.read_bytes()).hexdigest()
    command = (inspect.getsource(unpack) + "\n" + inspect.getsource(run_worker)
               + "\nrun_worker(" + repr(opts.bucket) + ", " + repr(digest) + ", " + repr(FILES) + ")\n")
    compile(command, "<vertex-worker>", "exec")
    spec = {
        "scheduling": {"strategy": "SPOT", "timeout": "1200s", "disableRetries": True},
        "workerPoolSpecs": [{
            "machineSpec": {"machineType": "n1-standard-4", "acceleratorType": "NVIDIA_TESLA_T4",
                            "acceleratorCount": 1},
            "replicaCount": 1,
            "diskSpec": {"bootDiskType": "pd-standard", "bootDiskSizeGb": 100},
            "containerSpec": {"imageUri": IMAGE, "command": ["python", "-u", "-c", command]},
        }],
    }
    opts.output.write_text(json.dumps(spec, indent=2) + "\n")
    print("Wrote", opts.output, "payload SHA256", digest)


if __name__ == "__main__":
    main()
