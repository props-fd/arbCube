# Google Vertex AI training and full-solve replication

The archived Google Vertex AI job finished successfully in the US Central region. A single Spot NVIDIA Tesla T4 ran PyTorch 2.4.0 with CUDA 12.4. The worker trained four models with two seeds, saved all eight checkpoints, generated held-out predictions for each checkpoint and recorded CUDA gradients and optimizer state. The job completed 13,824 optimizer updates. The service recorded 3 minutes 1 second from running to terminal success, after waiting for initial provisioning. [Provider job record](job.json) · [Worker log](worker.log) · [Google Cloud job](https://console.cloud.google.com/vertex-ai/training/custom-jobs/locations/us-central1/2729172792841863168?project=arbcube)

At launch, the project's active, instrumentless education billing account showed the CS224W grant with $50 remaining. The job used one worker with a 720-second limit and automatic retries disabled. The worker stopped and the temporary Cloud Storage bucket was deleted after the files were verified. The final posted charge against the grant was unverified at publication.

The cloud received only the oriented candidate features, available choices, labels and split indices. The training script was identical to the version in this directory's parent (SHA-256 `4779f606c893b061941b6e70d81205ccc81d9f5fd3f061dfc136cf1ed665bc8e`). The deidentified compressed input had SHA-256 `e560fa27623df207c7d81fcdd0305059c2fb7bbf7a6638359186b4c26582649e`. All athlete-clustered comparisons were computed locally after downloading predictions. Reported intervals resample athletes conditional on the two fitted checkpoints.

| T4 ensemble | Before starting the pair | After two observed turns |
|---|---:|---:|
| Flat multilayer perceptron | 64.39% | 78.55% |
| Candidate-shared multilayer perceptron | 68.36% | 91.32% |
| Rewired graph | 66.89% | 90.63% |
| Physical graph | 68.79% | 90.75% |

The graph gained 4.40 points over the standard perceptron at the boundary (paired 95% athlete interval 3.23–6.48). After two turns the difference was 12.20 points (10.36–12.92). The shared perceptron slightly led the physical graph after observing two turns. The split contains 3,319 stages and evaluates two predictions per stage. The physical graph has 27,231 trainable parameters, the flat model has 70,592 and the candidate-shared perceptron has 23,974. [GPU and CPU comparison](comparison.json)

Using the T4 checkpoints for inference, the standalone graph planner solved 240/240 official scrambles. It averaged 57.03 turns and the shortest first insertion averaged 57.00. On 240 recorded human cross prefixes, the graph selected the recorded pair 161 times and the standard perceptron did so 155 times. All selected paths finished the cube. [Official scramble-to-solved paths](standalone_plans.jsonl.gz) · [Human-prefix paths and labels](pair_plans.jsonl)

To reproduce, use the dataset-building command in the [pair-intent README](../README.md). On a CUDA machine run the commands below from the human-style planner directory. Adjust the output directory for an independent run.

```sh
python pair_intent/train.py --data /tmp/pair-choices.npz --device cuda --out /tmp/pair-cuda --arms graph flat shared rewired --seeds 51 224 --epochs 24
python pair_intent/compare_devices.py --data /tmp/pair-choices.npz --reference pair_intent/results --replica /tmp/pair-cuda --output /tmp/pair-cuda/comparison.json
python pair_intent/completions.py --neural-predictions /tmp/pair-cuda --out /tmp/pair-cuda
python pair_intent/benchmark_solve_intent.py --weights /tmp/pair-cuda --out /tmp/pair-cuda
python pair_intent/solve_intent.py "R U2 F2" --weights pair_intent/vertex
```
