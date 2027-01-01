# gym-coach-agent — Claude Code context

> Scaffolded 05/11/2026 by /new-project. Keep under ~60 lines forever — global doctrine lives in `~/.claude/CLAUDE.md`, working md in `OneDrive\dev\repos\gym-coach-agent\`.

## What this is
B1 — a serverless RAG coaching agent on AWS over my own Hevy training log and open-access sports-science papers. Every answer is cited. CI runs unit tests. With `AWS_ROLE_ARN` set, the gate checks recall@5, faithfulness when the baseline includes it, and prompt injections. Cost is measured separately by `eval/cost.py`. The stack runs in eu-north-1 (built there 26/11/2026, also the default for `scripts/ask.py`) with Lambda (ingest, retrieve, answer), S3, S3 Vectors, Bedrock (Claude Haiku 4.5 for answers), Terraform, one signed HTTPS endpoint over the full log, and a capped public page over the papers and ten sample sessions (`infra/public.tf`, off switch `scripts/public_switch.py`).
Spec: `C:\Users\samra\OneDrive\dev\life\career\b1\SPEC.md` (SIGNED 05/11/2026). The full Hevy export (`life\career\b1\data\*.csv`) is personal data and stays out of git by default; only a 10-session sample may be committed (SPEC.md §4).

## Run / build / test
- build: `uv run python scripts/package.py`
- test: `uv run pytest -q`
- run: `uv run python scripts/ask.py --region eu-north-1 --question "<question>"` (calls AWS, so it can bill: see Fences)

## Fences
- The full Hevy export is never committed without Samrath's say-so (SPEC.md §4); `data/` and `*.csv` are git-ignored.
- £0 out of pocket: stop and ask before anything that could bill, and if credits fall below $50 (SPEC.md §6). Never OpenSearch Serverless (SPEC.md §4).
- No secrets or AWS keys in the repo.
- The public page is open. `terraform apply` closes it unless given `-var public_open=true`. Open it again only on Samrath's word. To close it: `uv run python scripts/public_switch.py off` (or `shut` in a flood).

## State
- Current state = newest dated handoff in `vault\dev\repos\gym-coach-agent\handoffs\`; tasks in `vault\dev\repos\gym-coach-agent\tasks.md`.
- Close every session with /session-close.
