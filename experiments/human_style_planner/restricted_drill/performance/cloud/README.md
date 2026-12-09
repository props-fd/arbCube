# Recorded Google Cloud training

All three jobs ran in Vertex AI, project `arbcube`, region `us-central1`, on one Spot NVIDIA Tesla T4 per job. The project was linked to the CS224W education grant. A billing-account check and a fresh positive course-credit observation preceded each submission. The worker was limited to 45 minutes with automatic retries disabled. Cost posting in Cloud Billing can lag the job.

| Job | Training work | Google Cloud |
|---|---|---|
| Three graph architectures | Mixed corner-and-edge patterns, a four-turn move tree and a search tree from both sides of the board, each with a shared perceptron and a rewired control. A second seed repeats the mixed graph and perceptron. | [Job 5524513980694921216](https://console.cloud.google.com/vertex-ai/training/custom-jobs/locations/us-central1/5524513980694921216?project=arbcube) |
| Expanded depth curriculum | Four-piece patterns in four equivalent views, auxiliary distance supervision, and two seeds | [Job 3344771761047601152](https://console.cloud.google.com/vertex-ai/training/custom-jobs/locations/us-central1/3344771761047601152?project=arbcube) |
| Expanded six-piece training | Six-piece patterns, 293,544 distinct decisions, a graph, a shared perceptron and a rewired control | [Job 1530947011124133888](https://console.cloud.google.com/vertex-ai/training/custom-jobs/locations/us-central1/1530947011124133888?project=arbcube) |

Each directory contains the terminal provider status, hashes of the training inputs, the submitted configuration, training logs, checkpoints and evaluation outputs. The submit-time buckets were temporary. The configuration generators take an explicit staging-bucket name and create a local payload and job specification. Use the original drill’s documented course-billing checks before submitting a paid job. [Course project configuration](../../vertex/README.md) · [Google’s education credit policy](https://support.google.com/google-cloud-higher-ed/answer/10322773?hl=en)
