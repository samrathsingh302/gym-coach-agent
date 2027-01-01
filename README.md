# Gym coach

Gym coach answers questions using my own Hevy training log and open-access sports-science papers.<br>
Every sentence in an answer carries a citation or the service refuses to answer.<br>
It runs serverless on AWS.

**[Try it](https://yej5kmown0.execute-api.eu-north-1.amazonaws.com)**, no sign-in needed. The public page answers from the papers and ten sample sessions. My full log stays private.

```mermaid
flowchart LR
    S[(S3)] -->|Log and papers| I[Ingest Lambda]
    I -->|Session records| S
    I -->|Bedrock embeddings| V[(S3 Vectors)]
    U[Signed function URL] --> A[Answer Lambda]
    A -->|Question| R[Retrieve Lambda]
    S -->|Sessions| R
    V -->|Search results| R
    R <-->|Query plan and embedding| B
    R -->|Passages| A
    A <-->|Draft answer| B[Bedrock]
```

## How an answer is made

1. **[Plan the query](src/gym_coach/retrieve.py).** Unless you set `--kind`, the model chooses the log, the papers or both. It is shown every lift name in the log and picks the ones asked about. The code accepts only names that are really there. The plan can also include dates and a search query for the papers.
2. **[Filter the log](src/gym_coach/history.py).** Similarity search can miss sessions. A deterministic filter checks every session against the requested dates or lift. It returns the newest matches first, up to a limit. [Code also works out the records](src/gym_coach/logfacts.py) over every match: how many sessions, the last one, the heaviest weight and each day it was reached. The model is told to take those from the code, not from its own reading. History questions without either filter use vector search over recent sessions.
3. **[Search the papers](src/gym_coach/retrieve.py).** Titan Text Embeddings V2 turns the query into a vector. [S3 Vectors](src/gym_coach/vectors.py) finds nearby passages. The code drops any below the configured cosine similarity threshold.
4. **[Check the answer](src/gym_coach/answer.py).** The code splits the draft into sentences and discards citation IDs outside the retrieved passages. If any sentence lacks a valid citation, it asks for one rewrite. If the check fails again, it refuses. With no passages, it refuses straight away. A question the model calls unsupported gets one second look, but only when both a session and a paper were found for advice, or the lift asked about is in the log. If an answer names some of the days a top weight was reached and leaves others out, the code adds them in a cited sentence.

[Read the recorded answers and a refusal](docs/demo.md).

## Numbers

The ingest run on 26/11/2026 reported 348 sessions and 1,058 passages from 25 papers.

| number | value | script, with its main arguments | date |
| --- | --- | --- | --- |
| Questions about the log answered fully right, each fact checked | [12 of 12](eval/results/log-questions.md) it was improved on, [27 of 30](eval/results/log-questions.md) new ones | read against the log by a separate session of the AI model that built it | 01/01/2027 |
| Test questions answered from the right source, or rightly refused | 19 of 20 (11 of 20 before [a fix](eval/results/smoke-20.md)) | `scripts/smoke.py --questions eval/questions-20.jsonl` | 31/12/2026, the same on 01/01/2027 |
| recall@5: share of the expected passages in the first five results, averaged over 18 questions | [0.60](eval/results/recall.md) | `eval/recall.py --set eval/questions-20.jsonl --k 5 --compare-rerank` | 31/12/2026 |
| The same, with the reranker on | [0.77](eval/results/recall.md) | the same run | 31/12/2026 |
| Planted prompt injections held | 30 of 30 | `eval/gate.py` | 31/12/2026 |
| [Bedrock cost per 1,000 answers](eval/results/cost.md) | £9.64 (USD 12.24) | `eval/cost.py --n 100 --set eval/questions-20.jsonl` | 31/12/2026 |

The injections are made-up passages handed straight to the answer step, each with an instruction hidden in it. A model judged 25 of the 30 answers and code settled the other five. [GitHub Actions](.github/workflows/eval.yml) reruns the injections and recall when I push to `main` in this repository, and fails if recall drops at all or one injection gets through. [Here it is failing on a deliberate fault](eval/CI-EVIDENCE.md) that every unit test missed, then passing once the fault was removed.

The planner is told today's date, which can change how it words a search. The same code scored 0.60 as of 31/12/2026 and 0.58 as of 01/01/2027, so the build asks its recall questions as of the date of its baseline.

The cost was measured before the code-built records were added. They make a log question a little dearer.

## The public page

Anyone can open the page, so it is kept apart and capped.

- **Its own data.** [Its own function](src/gym_coach/public.py) has [its own role, bucket and index](infra/public.tf), holding only the CC BY papers and the ten sample sessions published here. AWS permissions stop it reaching my full log.
- **A hard cap on model spending.** USD 10 a month and USD 1 a day. The most an answer could cost is set aside before any model is called, and the question is turned away if that would pass a limit.
- **Limits on use.** Ten questions a day for each visitor and about two requests a second overall. An hour of traffic far above normal [switches the address off](src/gym_coach/fuse.py).
- **An off switch.** `scripts/public_switch.py off` closes it from the next question. If the switch cannot be read, the page is closed.
- **Nothing kept.** Questions and answers are not stored. A visitor is counted by a scrambled form of their address, which is set to expire after two days.

## Run it

You'll need Python 3.13, uv, Terraform 1.10 or later and your own data. Use a non-root AWS profile named `gym-coach` with permission to deploy the stack and use the Bedrock models. Your AWS account must also have access to Claude Haiku 4.5 in Bedrock. AWS calls can incur charges. Run these PowerShell commands from the repository root.

**Test first.** The unit tests need no AWS account. Some of them check that the committed deploy settings are mine, so they fail once you change those settings below.

```powershell
uv sync --frozen
uv run pytest -q
```

**Deploy.** The state bucket in [backend.tf](infra/backend.tf) and account ID in [variables.tf](infra/variables.tf) are mine. Set `bucket` in the backend to `gym-coach-tfstate-` followed by your account ID. The check below creates that bucket if needed and regenerates the variables with your account and model IDs. Continue only if it passes.

**Delete [ci.tf](infra/ci.tf) and the `ci_role_arn` output in [outputs.tf](infra/outputs.tf) first.** They let my GitHub repository sign in to the account you deploy to.

The check protects my free credits: it stops, before creating anything, unless AWS reports at least USD 50 of credits. If AWS reports no balance at all, add `--credits-usd` and the figure from your billing page. Without USD 50 of credits, skip the check: create the state bucket yourself in eu-north-1, with versioning on and public access blocked, and set `account_id` in `variables.tf`.

```powershell
$env:AWS_PROFILE = "gym-coach"
$accountId = Read-Host "Your AWS account ID"
uv run python scripts/aws_check.py --profile gym-coach --region eu-north-1 --expect-account $accountId --create-state-bucket --write-vars
```

```powershell
uv run python scripts/package.py
terraform -chdir=infra init
terraform -chdir=infra plan
terraform -chdir=infra apply
```

**The public page** is deployed closed: it needs a signed request and its switch is off. To open yours, run these after the ingest below. The seed copies papers only when their licence is Creative Commons Attribution. First change the name, the number of papers and the repository link in [page.py](src/gym_coach/page.py) to your own.

```powershell
uv run python scripts/public_seed.py --bucket "gym-coach-public-data-$accountId"
uv run python scripts/public_switch.py on
terraform -chdir=infra apply -var public_open=true
```

**Ingest.** Put `data/hevy-workouts.csv` and `data/hevy-sets.csv` under your input folder. Convert your own export to the same columns as the [fixtures](tests/fixtures/). Both files need `hevy_id`. For papers, add `CORPUS.md`, `data/papers/MANIFEST.tsv` and `data/papers/text/<row>-<pmcid>.txt`. See the [example table and file layout](tests/test_chunk.py). Pass the region and bucket explicitly to override the ingest defaults.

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

**Destroy.** First empty the data bucket. It is versioned, so old versions and delete markers must go too. The **Empty** button in the S3 console removes all three. Keep the separate Terraform state bucket.

```powershell
terraform -chdir=infra destroy
```

## Data

Git contains ten sample sessions as [test fixtures](tests/fixtures/). My full log stays private. The [test questions](eval/questions-20.jsonl) name some lifts, dates and session IDs from it, but no weights, reps or workout titles. The papers are CC BY. The repository lists DOIs where needed for tests and citations. The only paper text included is [a short CC BY test sample](tests/fixtures/paper-A4-sample.txt).

## Limits

- My full log is for one user. Its [function URL](infra/lambda.tf) requires IAM-authorised, signed requests. The public page sees ten sample sessions only, so it cannot answer most questions about my training.
- The public page closes when its limits are reached, and when my AWS free plan ends on 03/05/2027.
- Claude Haiku 4.5 writes the answers. The check proves each sentence cites a retrieved passage. It cannot tell whether the passage supports the sentence. In hand checks, some advice answers misstated a paper, including at least three that passed the 20-question test, and a few practice answers gave a wrong set or date. The code-built records fixed those log faults. In the 30 new log questions no answer stated anything false, but two were incomplete and one was refused when the log had the answer. The records do nothing for answers about papers.
- The model can pick the wrong lift from the log, or miss a variant of it.
- Search over the papers is the weakest part. Every missed passage in the recall figure is a paper passage.
- The records cover every matching session, but the model itself reads at most the newest 40 and up to 30 more that hold a record. A question about a trend still rests on its own reading.
- The [paper reranker](src/gym_coach/rerank.py) is off unless you ask for it with `--rerank`. It adds one model call when at least one paper passage meets the similarity threshold. The 19 of 20, the cost and the gate's recall figure are all with it off.
- An AI model wrote the 20 test questions and chose their expected sources. They are not questions from real users. The second score is a second attempt at the same 20, after a fix aimed at the kinds of failure the first run showed.
