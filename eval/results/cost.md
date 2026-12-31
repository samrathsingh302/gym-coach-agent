## cost per 1,000 answers — set questions-20 — 2026-12-31

command: `uv run python eval/cost.py --n 100 --set eval/questions-20.jsonl --workers 2 --out <file>`
date: 2026-12-31
prices: https://aws.amazon.com/bedrock/pricing/ (read 2026-12-31); USD→GBP 0.78696 (ECB euro foreign exchange reference rates for 2026-12-31 (USD 1.0585, GBP 0.83300 per EUR), https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml)

cost per 1,000 answers = £9.64 (USD 12.24) from 100 questions, 972618 tokens

| stage | model | units (100 answers) | USD (100 answers) | USD per 1,000 answers |
|---|---|---|---|---|
| answer input | eu.anthropic.claude-haiku-4-5-20251001-v1:0 | 695674 tokens | 0.765241 | 7.6524 |
| answer output | eu.anthropic.claude-haiku-4-5-20251001-v1:0 | 21429 tokens | 0.117859 | 1.1786 |
| plan input | eu.anthropic.claude-haiku-4-5-20251001-v1:0 | 240870 tokens | 0.264957 | 2.6496 |
| plan output | eu.anthropic.claude-haiku-4-5-20251001-v1:0 | 13885 tokens | 0.076367 | 0.7637 |
| embed | amazon.titan-embed-text-v2:0 | 760 tokens | 0.000016 | 0.0002 |
| rerank | cohere.rerank-v3-5:0 | 0 queries | 0.000000 | 0.0000 |

This is the Bedrock model cost only. Lambda, S3 and S3 Vectors are not in it. The 100 answers ask the 20 test questions five times each, with the reranker off. Two of the 20 questions expect a refusal.
