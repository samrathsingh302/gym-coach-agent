# Gym coach

Gym coach answers questions using my own Hevy training log and open-access sports-science papers.<br>
Every sentence in an answer carries a citation or the service refuses to answer.<br>
It runs serverless on AWS.

```mermaid
flowchart LR
    S[(S3)] -->|Log and papers| I[Ingest Lambda]
    I -->|Session records| S
    I -->|Bedrock embeddings| V[(S3 Vectors)]
    U[Signed function URL] --> A[Answer Lambda]
    A -->|Question| R[Retrieve Lambda]
    S -->|Sessions| R
    V -->|Search results| R
    R -->|Passages| A
    A <-->|Draft answer| B[Bedrock]
```

## How an answer is made

1. **[Plan the query](src/gym_coach/retrieve.py).** Unless you set `--kind`, the model chooses the log, the papers or both. The plan can include dates, a lift name and a search query for the papers.
2. **[Filter the log](src/gym_coach/history.py).** Similarity search can miss sessions. A deterministic filter checks every session against the requested dates or lift. It returns the newest matches first, up to a limit. History questions without either filter use vector search over recent sessions.
3. **[Search the papers](src/gym_coach/retrieve.py).** Titan Text Embeddings V2 turns the query into a vector. [S3 Vectors](src/gym_coach/vectors.py) finds nearby passages. The code drops any below the configured cosine similarity threshold.
4. **[Check the answer](src/gym_coach/answer.py).** The code splits the draft into sentences and discards citation IDs outside the retrieved passages. If any sentence lacks a valid citation, it asks for one rewrite. If the check fails again, it refuses. With no passages, it refuses straight away.

[Read the recorded answers and a refusal](docs/demo.md).

## Numbers

The ingest run on 26/11/2026 reported 348 sessions and 1,058 passages from 25 papers.

| number | value | command | date |
| --- | --- | --- | --- |
<!-- NUMBERS: filled by the seat from printed output -->

## Run it

You'll need Python 3.13, uv, Terraform and your own data. Use a non-root AWS profile named `gym-coach` with permission to deploy the stack and use the Bedrock models. AWS calls can incur charges. Run these PowerShell commands from the repository root.

**Deploy.** The state bucket in [backend.tf](infra/backend.tf) and account ID in [variables.tf](infra/variables.tf) are mine. Set `bucket` in the backend to `gym-coach-tfstate-` followed by your account ID. The check below creates that bucket if needed and regenerates the variables with your account and model IDs. Continue only if it passes.

```powershell
$env:AWS_PROFILE = "gym-coach"
$accountId = Read-Host "Your AWS account ID"
uv sync --frozen
uv run python scripts/aws_check.py --profile gym-coach --region eu-north-1 --expect-account $accountId --create-state-bucket --write-vars
```

```powershell
uv run python scripts/package.py
terraform -chdir=infra init
terraform -chdir=infra plan
terraform -chdir=infra apply
```

**Ingest.** Put `data/hevy-workouts.csv` and `data/hevy-sets.csv` under your input folder. Both need `hevy_id`, as in the [fixtures](tests/fixtures/). For papers, add `CORPUS.md`, `data/papers/MANIFEST.tsv` and `data/papers/text/<row>-<pmcid>.txt`. See the [example table and file layout](tests/test_chunk.py). Pass the region and bucket explicitly to override the ingest defaults.

```powershell
$folder = Read-Host "Path to your input folder"
$bucket = terraform -chdir=infra output -raw data_bucket
uv run python scripts/ingest.py --b1 $folder --source all --dry-run
uv run python scripts/ingest.py --b1 $folder --source all --profile gym-coach --region eu-north-1 --bucket $bucket
```

**Ask.** The client reads the function URL from Terraform and signs the request.

```powershell
uv run python scripts/ask.py --region eu-north-1 --question "How long should I rest between sets for muscle growth?"
```

**Test.** The unit tests also run without a deployment.

```powershell
uv run pytest -q
```

**Destroy.** First empty the versioned S3 data bucket, including all object versions and delete markers. Keep the separate Terraform state bucket.

```powershell
terraform -chdir=infra destroy
```

## Data

Git contains ten sample sessions as [test fixtures](tests/fixtures/). My full log stays private. The papers are CC BY. The repository lists DOIs where needed for tests and citations. The only paper text included is [a short CC BY test sample](tests/fixtures/paper-A4-sample.txt).

## Limits

- This is for one user. There is no web page or public access. The [function URL](infra/lambda.tf) requires IAM-authorised, signed requests so strangers cannot spend my AWS credits.
- Claude Haiku 4.5 writes the answers. The check proves each sentence cites a retrieved passage. It cannot tell whether the passage supports the sentence.
- Lift names must follow the log's word order. “incline bench press” matches “Incline Bench Press (Dumbbell)”. “incline dumbbell bench press” does not.
- The [paper reranker](src/gym_coach/rerank.py) is in the code. The Terraform deployment leaves it disabled.
- An AI model wrote the 20 test questions and chose their expected sources. They are not questions from real users.
