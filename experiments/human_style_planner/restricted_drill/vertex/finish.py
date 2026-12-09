"""Wait for a submitted Vertex drill, verify its artifacts and optionally clear its staging bucket."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from submit import EDUCATION_ACCOUNT, HERE, PROFILE, PROJECT, REGION


FILES = {"summary.json", "predictions.npz", "worker.log"} | {
    f"{model}_2_4529.{ext}" for model in ("graph_48", "shared_80", "rewired_48")
    for ext in ("json", "pt")
}
INPUT = "input/payload.tar.gz"
EXPECTED = {INPUT} | {"result/" + name for name in FILES}


def cloud(*command):
    return subprocess.check_output(
        ["gcloud", "--quiet", "--configuration=" + PROFILE, "--project=" + PROJECT, *command],
        text=True,
    ).strip()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wait_for_job(receipt):
    token = receipt["run_label"]
    display_name = "arbcube-drill-" + token
    require(re.fullmatch("[0-9a-f]{32}", token) and
            (receipt["project"], receipt["region"], receipt["configuration"], receipt["billing_account"],
             receipt["bucket"], receipt["display_name"]) ==
            (PROJECT, REGION, PROFILE, "billingAccounts/" + EDUCATION_ACCOUNT,
             "gs://" + display_name, display_name), "Receipt does not identify this project's generated run.")
    job = receipt["job_name"]
    if not job:
        matches = json.loads(cloud("ai", "custom-jobs", "list", "--region=" + REGION,
                                   "--filter=labels.arbcube_run=" + token, "--format=json(name)"))
        require(len(matches) == 1, "Could not recover a single submitted job from this receipt.")
        job = matches[0]["name"]
    require(re.fullmatch(r"projects/(arbcube|880844786042)/locations/us-central1/customJobs/[0-9]+", job),
            "Job ID does not belong to the arbCube project and region.")
    previous = None
    while True:
        entry = json.loads(cloud("ai", "custom-jobs", "describe", job.split("/")[-1], "--region=" + REGION,
                                 "--format=json(name,state,labels,displayName,jobSpec.workerPoolSpecs)"))
        require(entry["name"].split("/")[-1] == job.split("/")[-1] and
                entry["displayName"] == display_name and entry["labels"].get("arbcube_run") == token,
                "Live job does not match the local run receipt.")
        state = entry["state"]
        if state != previous:
            print(job, state, flush=True)
            previous = state
        if state == "JOB_STATE_SUCCEEDED":
            return entry
        require(state in {"JOB_STATE_PENDING", "JOB_STATE_QUEUED", "JOB_STATE_RUNNING",
                          "JOB_STATE_UPDATING"}, "Job ended without success: " + state)
        time.sleep(20)


def inventory(bucket):
    rows = json.loads(cloud("storage", "objects", "list", bucket + "/**", "--raw",
                            "--format=json(name,generation,md5Hash)"))
    result = {entry["name"]: entry for entry in rows}
    require(len(result) == len(rows), "Bucket contains multiple generations of the same object.")
    return result


def verify(directory, drill):
    subprocess.run([sys.executable, "-E", str(HERE / "verify_outputs.py"), str(directory),
                    "--drill-dir", str(drill)], check=True)


def finish(run, drill, cleanup):
    receipt = json.loads((run / "submission.json").read_text())
    job = wait_for_job(receipt)
    bucket = receipt["bucket"]
    owned = {"bucket": bucket, "job": job["name"], "run_label": receipt["run_label"]}
    outputs = run / "verified-results"
    input_path = run / "payload.tar.gz"
    payload = input_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    command = job["jobSpec"]["workerPoolSpecs"][0]["containerSpec"]["command"]
    require(repr(bucket[5:]) in command[-1] and repr(digest) in command[-1],
            "Vertex job references a different input bucket or payload.")

    if not outputs.exists():
        remote = inventory(bucket)
        require(EXPECTED.issubset(remote), "One or more expected outputs are missing.")
        snapshot = {key: remote[key] for key in sorted(EXPECTED)}
        expected_md5 = base64.b64encode(hashlib.md5(payload).digest()).decode()
        require(snapshot[INPUT]["md5Hash"] == expected_md5, "Staged input differs from submitted payload.")
        with TemporaryDirectory(prefix=".drill-download-", dir=run) as temporary:
            directory = Path(temporary) / "verified-results"
            directory.mkdir()
            sources = []
            for key, entry in snapshot.items():
                require(re.fullmatch("[0-9]+", str(entry["generation"])), "Invalid object generation.")
                if key != INPUT:
                    sources.append(bucket + "/" + key + "#" + str(entry["generation"]))
            cloud("storage", "cp", *sources, str(directory))
            for name in FILES:
                actual = base64.b64encode(hashlib.md5((directory / name).read_bytes()).digest()).decode()
                require(actual == snapshot["result/" + name]["md5Hash"], "Checksum mismatch: " + name)
            verify(directory, drill)
            marker = {**owned, "objects": snapshot}
            (directory / "download.json").write_text(json.dumps(marker, indent=2) + "\n")
            directory.rename(outputs)
    else:
        require(outputs.is_dir() and not outputs.is_symlink(), "Existing result path is not a real directory.")
        marker = json.loads((outputs / "download.json").read_text())
        require(all(marker[k] == v for k, v in owned.items()), "Local outputs belong to another run.")
        snapshot = marker["objects"]
        require(set(snapshot) == EXPECTED, "Invalid verified object list.")
        for name in FILES:
            actual = base64.b64encode(hashlib.md5((outputs / name).read_bytes()).digest()).decode()
            require(actual == snapshot["result/" + name]["md5Hash"], "Changed local artifact: " + name)
        verify(outputs, drill)
    print("Verified results:", outputs, flush=True)
    if not cleanup:
        return

    # An exact filtered list also covers a retry after a successful deletion.
    buckets = json.loads(cloud("storage", "buckets", "list", "--filter=name=" + bucket[5:],
                               "--format=json(name)"))
    if not buckets:
        print("Staging bucket is already absent.")
        return
    require(buckets == [{"name": bucket[5:]}], "Bucket ownership check failed.")
    remaining = inventory(bucket)
    require(all(key in snapshot and entry == snapshot[key] for key, entry in remaining.items()),
            "Unexpected or replaced objects in the staging bucket. Leaving the bucket intact.")
    for key, entry in remaining.items():
        cloud("storage", "rm", bucket + "/" + key, "--if-generation-match=" + str(entry["generation"]))
    cloud("storage", "buckets", "delete", bucket)
    print("Deleted the verified run's empty staging bucket:", bucket)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--drill-dir", type=Path, default=HERE.parent)
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    try:
        finish(args.run_dir.resolve(), args.drill_dir.resolve(), args.cleanup)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
