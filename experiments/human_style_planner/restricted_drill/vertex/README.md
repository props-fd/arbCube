# Google Cloud GPU replication of the two-face drill

Vertex AI trained three models on one Spot Tesla T4 in `us-central1`. They used 77,544 training decisions, the same 11 epochs, the original validation-selected architectures, and seed 4529. The worker recorded 5,016 optimizer updates with CUDA gradients and Adam moments for each model's first update. The input, checkpoints, predictions, and optimizer evidence were checked locally. [Vertex AI job](https://console.cloud.google.com/vertex-ai/training/custom-jobs/locations/us-central1/7936754531105243136?project=arbcube) · [Provider job record](job.json) · [Worker log](results/worker.log) · [Checkpoint replay](verification.txt)

| Model | Shortest first commands | Accuracy |
|---|---:|---:|
| Legal Move-Tree Graph Neural Network | 7,568 / 12,600 | 60.06% |
| Action-Shared Multilayer Perceptron | 7,463 / 12,600 | 59.23% |
| Rewired Move-Tree Graph Neural Network | 7,143 / 12,600 | 56.69% |

The 12,600 decisions cover the existing 3,150 held-out boards under four command rules. Each success is a first move that can lead to a shortest full solution. The graph gained 0.83 percentage points over the shared perceptron (95% paired board-bootstrap interval 0.20 to 1.46) and 3.37 points over the rewired graph (2.51 to 4.25). This run replicates first-move prediction with a new training seed. The earlier whole-solution planner experiments are recorded in the parent study. [Predictions, checkpoints, and accuracy summary](results/summary.json) · [Whole-solution study](../README.md)

## Reproduce on Google Cloud

The Mac training commands use `--device mps`. To train on Google Cloud, submit a Vertex AI custom training job. The project-specific `arbcube-student` Google Cloud CLI profile has access to the `arbcube` project. The user's default login received permission errors for both Vertex AI and project billing. The launcher pins the working profile, project, region, and linked education billing account. Both the GPU and training data stay in the same region; the temporary bucket holds only the training bundle and its outputs.

1. In the linked Billing Account for Education, open Credits and read the available, unexpired CS224W course balance. Google documents that course-account service stops when credits run out. The launch checks the project billing link and requires the freshly observed amount. The credit page can lag recent usage. [Education credits](https://console.cloud.google.com/billing/011C29-E8C005-70A411/credits?project=arbcube) · [Google Cloud education policy](https://support.google.com/google-cloud-higher-ed/answer/10322773?hl=en)
2. From the `restricted_drill` directory, use a new local run directory and replace `AMOUNT` with the observed dollar balance. The submission creates one Spot Tesla T4 worker with a 20-minute job timeout and retries disabled. A local receipt records the unique bucket and job name.

   ```sh
   python vertex/submit.py --available-education-credit-usd AMOUNT --run-dir ~/arbcube-runs/drill-01
   ```

3. Wait for the submitted job, download its outputs, verify the three checkpoints on CPU, and clean up this run's staging bucket. This command can be run again if the connection drops.

   ```sh
   python vertex/finish.py ~/arbcube-runs/drill-01 --cleanup
   ```

The archived run can also be verified locally from this directory with `python vertex/verify_outputs.py vertex/results`. The course grant page displayed $50.00 before submission and again immediately after completion. The final posted charge is unverified. Vertex recorded 2 minutes 1 second from worker start to job completion. The temporary staging objects and bucket were removed after checkpoint verification.
