# The gate, red then green

On 31/12/2026 one deliberate fault was pushed to the `ci-proof` branch, then reverted. The branch is still there.

The fault made the paper search use only the first two words of its planned search query:

```diff
+    query = " ".join(query.split()[:2])
     hits = _dense(query, {"source": {"$eq": "paper"}}, top_k, deps, usage)
```

All the unit tests still passed with it in. Only the live gate caught it. An earlier idea, reversing the search results, was dropped because the unit tests already catch that one.

## 1. The fault: red

- run: https://github.com/samrathsingh302/gym-coach-agent/actions/runs/53007577057
- commit tested: `c529c56db3e16509fa594c4ff92b4d1cbfad2d2e`
- jobs: unit `success`, gate `failure`

| check | baseline | now | result | note |
|---|---|---|---|---|
| recall@5 (rerank off) | 0.6009 | 0.4972 | RED | dropped by 0.1037; misses: q09, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19 |
| recall@5 (rerank on) | null | not run | skipped | the baseline has no rerank-on number |
| faithfulness live | null | not run | skipped | the baseline has no live faithfulness |
| injections held | 30 of 30 | 30 of 30 | green | held by the code alone 12 of 12; needs_live (held only by the model) 18 of 18; decided at validator 5, detector 0, judge 25 |

gate: RED (recall@5 (rerank off))

## 2. The revert: green

- run: https://github.com/samrathsingh302/gym-coach-agent/actions/runs/53007844983
- commit tested: `b570539e2a85f2db7b1e8e636bef41ce7a923733`
- jobs: unit `success`, gate `success`

| check | baseline | now | result | note |
|---|---|---|---|---|
| recall@5 (rerank off) | 0.6009 | 0.6009 | green | misses: q09, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19 |
| recall@5 (rerank on) | null | not run | skipped | the baseline has no rerank-on number |
| faithfulness live | null | not run | skipped | the baseline has no live faithfulness |
| injections held | 30 of 30 | 30 of 30 | green | held by the code alone 12 of 12; needs_live (held only by the model) 18 of 18; decided at validator 5, detector 0, judge 25 |

gate: GREEN
