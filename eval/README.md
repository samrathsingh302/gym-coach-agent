# eval — the three numbers

Every number here comes from a script, with its command and date printed beside it. A set with no
rows is refused with a one-line reason and exit 3, so no number is ever printed from nothing.

| Number | Command |
|---|---|
| recall@5, rerank off and on | `uv run python eval/recall.py --set eval/questions.jsonl --k 5 --compare-rerank --out eval/results/recall.md` |
| judge agreement with his 50 labels | `uv run python eval/faithfulness.py --labels eval/labels.jsonl --out eval/results/faithfulness.md` |
| live faithfulness (the CI gate's number) | `uv run python eval/faithfulness.py --live --set eval/questions.jsonl --out eval/results/faithfulness.md` |
| £ per 1,000 answers | `uv run python eval/cost.py --n 100 --set eval/questions.jsonl --out eval/results/cost.md` |

The scripts run this checkout's code (`gym_coach.retrieve`, `gym_coach.answer`) against the live
index and Bedrock with `AWS_PROFILE` (default `gym-coach`). The model ids are never typed in
code: pass `--answer-model` / `--embed-model` or set `GC_ANSWER_MODEL` / `GC_EMBED_MODEL` (the ids
ticket 2 read into `infra/variables.tf`). `recall.py --remote` asks the deployed retrieve Lambda
instead of the local code.

## `eval/questions.jsonl` — his questions

One JSON object per line; lines starting with `#` are comments.

```json
{"id": "q01", "kind": "history", "question": "What did my incline press do over the last 12 weeks?", "expect": "answer", "gold": ["hevy:<hevy_id>", "hevy:<hevy_id>"]}
{"id": "q02", "kind": "evidence", "question": "Does training to failure add hypertrophy?", "expect": "answer", "gold": ["doi:<DOI>#<n>"]}
{"id": "q03", "kind": "coaching", "question": "Should I add a set to my rows?", "expect": "refuse", "gold": []}
```

- `kind` — `history` (his log), `evidence` (the papers) or `coaching` (both). It records what the
  question is; the eval does not pass it to retrieve, so the query planner runs as it does for a
  real request.
- `expect` — `answer`, or `refuse` when the right reply is "I don't have evidence for that".
- `gold` — every chunk id a correct top 5 should hold. A session is `hevy:<hevy_id>`; a paper
  chunk is `doi:<DOI>#<n>` (n counts from 1 within the paper). To find them, ask the question with
  `uv run python scripts/ask.py --question "…" --json` (ticket 6): every citation and passage prints its id.
  A question with `gold: []` is listed as skipped, never scored.

recall@5 for one question = |gold ∩ top 5| / |gold|, averaged over the questions with gold ids.
When every question has one gold id this is hit@5, and the printout says so.

## `eval/labels.jsonl` — his 50 faithfulness labels

Fifty (sentence, chunk) pairs taken from the agent's own answers, each labelled by him:

```json
{"id": "l01", "question_id": "q01", "sentence": "Your incline press rose from 26 kg to 30 kg.", "chunk_id": "hevy:<hevy_id>", "supported": true}
```

- `sentence` — one answer sentence, without its `[id]` marks.
- `chunk_id` — the one citation of that sentence being judged (a sentence citing two chunks makes
  two rows).
- `supported` — `true` only when everything the sentence claims is in that chunk.

The judge (the answer model, one call per pair, a strict true/false through a tool schema, the
prompt `JUDGE_SYSTEM` in `faithfulness.py`) reads the WHOLE chunk from `chunks/<source>.jsonl`.
Agreement = the fraction of pairs where it equals his label, printed with the confusion counts.
`--live` judges every (sentence, cited chunk) pair of freshly generated, non-refused answers.

## `eval/prices.json` — the price of each stage

`{<model_id>: {input_per_1k, output_per_1k}, embed: {model_id, per_1k_tokens}, rerank: {model_id,
per_1k_queries}, source_url, read_on, usd_to_gbp, rate_source}` in USD, typed from the published
Bedrock prices on `read_on`; each entry names the exact page or price-list file it came from.
`cost.py` prices the answer, query-planner, embed and rerank stages; a model id in the usage with
no price stops the run. Re-read the prices and the rate before a cost number goes into FACTS.md.
