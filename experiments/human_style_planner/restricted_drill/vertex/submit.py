"""Submit a single restricted-drill Vertex job against the CS224W education account."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

from build_payload import build


HERE = Path(__file__).resolve().parent
PROJECT = "arbcube"
REGION = "us-central1"
PROFILE = "arbcube-student"
EDUCATION_ACCOUNT = "011C29-E8C005-70A411"


def credit_value(raw):
    try:
        credit = Decimal(raw)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Enter the observed USD balance.") from None
    if not credit.is_finite() or not 0 < credit <= 50:
        raise argparse.ArgumentTypeError("Expected a positive remaining grant balance of at most $50.")
    return credit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-education-credit-usd", type=credit_value, required=True,
                        help="Current unexpired balance just verified on the education billing Credits page")
    parser.add_argument("--run-dir", required=True, type=Path, help="New directory for run identity and recovery")
    parser.add_argument("--drill-dir", type=Path, default=HERE.parent)
    args = parser.parse_args()
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        parser.error("Install the Google Cloud CLI and ensure gcloud is on PATH.")

    def cloud(*command):
        return subprocess.check_output([gcloud, "--quiet", f"--configuration={PROFILE}",
                                        f"--project={PROJECT}", *command], text=True).strip()

    billing = json.loads(cloud("billing", "projects", "describe", PROJECT, "--format=json"))
    expected = "billingAccounts/" + EDUCATION_ACCOUNT
    if billing.get("billingEnabled") is not True or billing.get("billingAccountName") != expected:
        raise SystemExit("Project billing is disabled or linked to a different account.")
    account = json.loads(cloud("billing", "accounts", "describe", EDUCATION_ACCOUNT, "--format=json"))
    if account.get("open") is not True or account.get("name") != expected:
        raise SystemExit("The verified education billing account is unavailable or closed.")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    token = uuid.uuid4().hex
    bucket = "arbcube-drill-" + token
    job = "arbcube-drill-" + token
    uri = "gs://" + bucket
    state = {"project": PROJECT, "region": REGION, "configuration": PROFILE, "billing_account": expected,
             "observed_available_education_credit_usd": str(args.available_education_credit_usd),
             "bucket": uri, "display_name": job, "run_label": token, "job_name": None,
             "lookup": (f"gcloud --configuration={PROFILE} --project={PROJECT} ai custom-jobs list "
                        f"--region={REGION} --filter=labels.arbcube_run={token} --format='table(name,state)'")}
    manifest = run_dir / "submission.json"

    def record(stage):
        state["stage"] = stage
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(manifest)
        print(stage, flush=True)

    print(f"Receipt: {manifest}\nBucket: {uri}\nFind job: {state['lookup']}", flush=True)
    record("preparing local payload")
    payload = run_dir / "payload.tar.gz"
    spec = run_dir / "job-spec.json"
    build(args.drill_dir, payload)
    subprocess.run([sys.executable, str(HERE / "vertex_spec.py"), "--bucket", bucket, "--payload",
                    str(payload), "--output", str(spec)], check=True)
    record("creating a new private staging bucket")
    cloud("storage", "buckets", "create", uri, f"--location={REGION}", "--uniform-bucket-level-access",
          "--public-access-prevention", "--soft-delete-duration=0")
    record("bucket created; uploading payload")
    cloud("storage", "cp", str(payload), uri + "/input/payload.tar.gz")
    record("job submission attempted; use lookup before any further submission")
    resource = cloud("ai", "custom-jobs", "create", f"--region={REGION}", f"--display-name={job}",
                     f"--config={spec}", f"--labels=course=cs224w,arbcube_run={token}", "--format=value(name)")
    if not re.fullmatch(r"projects/[^/\s]+/locations/us-central1/customJobs/\d+", resource):
        raise RuntimeError(f"Unrecognized job name {resource!r}. Recover the job ID with the printed lookup.")
    state["job_name"] = resource
    record("submitted")
    print(f"Job: {resource}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"{error}\nIf a receipt was created, inspect its stage and lookup command before retrying.")
