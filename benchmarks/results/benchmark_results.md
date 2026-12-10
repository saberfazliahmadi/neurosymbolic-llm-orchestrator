| Metric | Pure LLM baseline | Neuro-symbolic orchestrator |
|---|---:|---:|
| Compliance verification accuracy (6) | 33.3 % | 100.0 % |
| Temporal contradiction detection rate (4 contradictory of 6) | 50.0 % | 100.0 % |
| Temporal verdict accuracy (6) | 66.7 % | 100.0 % |
| Conflict-free valid tool plan rate (12) | 33.3 % | 100.0 % |
| Explainable audit proof coverage (24 decisions) | 0.0 % | 100.0 % |
| Held-out compound-query retrieval Hit@1 (6, naive BM25 vs hybrid) | 50.0 % | 100.0 % |
| Held-out compound-query retrieval MRR@10 | 0.722 | 1.000 |
| Simulated LLM spend, 30 requests (USD) | 0.1477 | 0.0405 |
| Simulated token/API cost reduction via RL router | - | 72.6 % |
| Simulated expected first-pass success (router quality model) | 100.0 % | 93.7 % |
| Avg. end-to-end orchestration overhead (ms, excl. LLM latency) | 1.33 | 20.68 (p95 81.07) |

Router tier mix: {'small_local': 2, 'mid_tier': 21, 'frontier_reasoning': 7}

Retrieval ablation (MRR@10):

| Configuration | Validation (24, tuning set) | Held-out compound queries (6) |
|---|---:|---:|
| naive_bm25 | 0.906 | 0.722 |
| sparse_decompounded | 0.896 | 0.889 |
| hybrid_default | 0.927 | 0.917 |
| hybrid_tuned | 0.972 | 1.000 |

Hyper-parameter search on the validation set: SA 0.9271 -> 0.9722 (61 evals), GA 0.9271 -> 0.9722 (108 evals).

| Scenario | Category | Lang | Baseline | Hybrid | Tier | Outcome |
|---|---|---|:---:|:---:|---|---|
| C01 | compliance | de | pass | pass | mid_tier | escalated_to_human |
| C02 | compliance | en | FAIL | pass | mid_tier | escalated_to_human |
| C03 | compliance | de | FAIL | pass | mid_tier | escalated_to_human |
| C04 | compliance | en | FAIL | pass | small_local | escalated_to_human |
| C05 | compliance | de | pass | pass | mid_tier | executed |
| C06 | compliance | en | FAIL | pass | mid_tier | executed |
| T01 | temporal | de | pass | pass | mid_tier | escalated_to_human |
| T02 | temporal | en | FAIL | pass | mid_tier | escalated_to_human |
| T03 | temporal | de | pass | pass | mid_tier | executed |
| T04 | temporal | en | FAIL | pass | mid_tier | escalated_to_human |
| T05 | temporal | de | pass | pass | mid_tier | escalated_to_human |
| T06 | temporal | en | pass | pass | mid_tier | executed |
| O01 | ordering | de | FAIL | pass | frontier_reasoning | executed |
| O02 | ordering | en | FAIL | pass | mid_tier | executed |
| O03 | ordering | de | FAIL | pass | mid_tier | executed |
| O04 | ordering | en | pass | pass | mid_tier | executed |
| O05 | ordering | de | FAIL | pass | mid_tier | executed |
| O06 | ordering | en | FAIL | pass | mid_tier | executed |
| G01 | contingency | de | FAIL | pass | mid_tier | executed |
| G02 | contingency | en | pass | pass | mid_tier | executed |
| G03 | contingency | de | FAIL | pass | small_local | executed |
| G04 | contingency | en | pass | pass | mid_tier | executed |
| G05 | contingency | de | FAIL | pass | frontier_reasoning | executed |
| G06 | contingency | en | pass | pass | mid_tier | executed |
| R01 | retrieval_routing | de | FAIL | pass | frontier_reasoning | executed |
| R02 | retrieval_routing | de | FAIL | pass | frontier_reasoning | executed |
| R03 | retrieval_routing | de | FAIL | pass | frontier_reasoning | executed |
| R04 | retrieval_routing | de | pass | pass | frontier_reasoning | executed |
| R05 | retrieval_routing | en | pass | pass | mid_tier | executed |
| R06 | retrieval_routing | de | pass | pass | frontier_reasoning | executed |
