# neurosymbolic-llm-orchestrator

[![CI](https://github.com/saberfazliahmadi/neurosymbolic-llm-orchestrator/actions/workflows/ci.yml/badge.svg)](https://github.com/saberfazliahmadi/neurosymbolic-llm-orchestrator/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy-lang.org/)

**A neuro-symbolic agent orchestrator for DACH supply-chain, logistics and SLA compliance, in German and English.** The LLM only translates free text into a typed frame; deterministic symbolic engines then verify the rules, the timelines and the tool plan before anything runs.

[Demo](#interactive-xai-console) · [Why It Matters](#in-30-seconds-why-pure-llms-fail-in-dach-logistics) · [Architecture](#architecture) · [Benchmarks](#benchmark-results-measured) · [Modules](#challenge--module-mapping) · [Quickstart](#quickstart) · [API](#api-endpoints) · [Glossary](#plain-english-glossary) · [Limitations](#limitations)

<p align="center">
  <img src="docs/assets/neurosymbolic_flow.gif" width="680" alt="Animated infographic: Why AI agents fail in production and how to fix it. Top: a standard AI agent passes a real-world request to an expensive LLM that guesses and calls tools blindly, with failure pills for missed rules, broken deadlines, wrong tool order and zero proof. Bottom: the open-source orchestrator finds the right policies, picks the cheapest model, extracts clean facts and checks rules and deadlines; when all checks pass it plans safe parallel steps and executes safely, and when a rule or deadline is violated it stops and escalates to a human with zero tools run and the exact proof attached.">
</p>
<p align="center"><sub>The idea in five seconds: the LLM only parses the request; a symbolic verifier checks rules and SLA timelines before any tool runs, and violations go to a human. The ~73% lower sim. cost figure comes from the offline benchmark: see <a href="#benchmark-results-measured">Benchmark Results (Measured)</a> for the full numbers and their caveats.</sub></p>

---

## In 30 Seconds: Why Pure LLMs Fail in DACH Logistics

| Scenario | What a Pure LLM Gets Wrong | What This Orchestrator Does |
|---|---|---|
| **Cold-chain vaccine reroute** (`SH-1042`, Hamburg → Zürich, console scenario 1: a temperature log "must be presented", no customs declaration is mentioned) | Reads the modal phrasing as a fact, approves, and calls 5 tools in the order mentioned, including dispatch before customs clearance. | Horn rules prove that `customs_declaration` and `temperature_log` are required and unmet. No tool runs; the case goes to a human with the exact rule trace (`req_customs`, `req_temp_log`). The [example request](#example-request) shows the same escalation through the API. |
| **Transitive SLA conflict** (customs inspection before unloading, unloading inside the dock slot, dock slot 09:00–11:00, inspection 10:00–12:00) | Checks only constraints between two directly given intervals, so the conflict that appears when all three are combined goes unnoticed. | Allen path-consistency (PC-2) combines all three constraints, empties the relation and pinpoints the contradiction before anything is booked. |
| **Interacting tool calls / unknown customs hold** | Calls tools in the order they are mentioned, so a later call can undo an earlier precondition; an unknown customs status is not planned for. | HTN + A* + POP build a threat-free plan and simulate every possible execution order first. When the customs status is unknown, AND-OR search builds a conditional plan: inspect, then branch. |

How the work is split:

- The **LLM** turns a free-text DE/EN case (*"Sendung SH-9001 mit Impfstoffen von Hamburg nach Zürich muss umgeleitet werden …"*) into a Pydantic-validated semantic frame.
- A **Horn-clause rule base** proves which obligations apply and whether they are met.
- **Allen interval algebra** checks SLA time windows across several constraints at once.
- **HTN, A\* and partial-order planning** produce a tool plan that is threat-free, cost-optimal and runs in parallel where possible. Every possible execution order is simulated before anything runs.
- A **reinforcement-learned router** sends each request to the cheapest LLM tier likely to handle it, and a **behavior tree** ties the steps together, retries, falls back to alternatives, and escalates to a human.

Every request returns a JSON audit trace containing the proof trees, the temporal network, the plan DAG, the routing decision and the cost. Everything runs **offline by default**: a deterministic extraction client stands in for the LLM. Setting three environment variables switches to any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, vLLM, Ollama).

*New to terms like Horn logic, Allen algebra, or POP? See the [Plain-English Glossary](#plain-english-glossary).*

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.png" width="100%" alt="Request flow: a DE/EN logistics request goes through hybrid retrieval (BM25, bigrams, concept-hash dense, German decompounding, RRF fusion) and the RL tier router (Q-learning / PPO), then LLM semantic frame extraction (Pydantic v2, retry and tier escalation), then symbolic verification by the Horn/Datalog knowledge base (forward and tabled backward chaining, proof trees) and the Allen interval network (PC-2, provenance, backtracking refinement). A decision gate asks whether the case is compliant and temporally consistent. No leads to human-in-the-loop escalation (RUNNING). Yes leads to planning (HTN, A* optimal bindings, POP parallel DAG or AND-OR contingency), a check that all linearizations are valid, and guarded tool execution with a JSON audit trace; failures fall back to human escalation.">
</p>

The tree that runs this (`src/orchestrator/behavior_tree/orchestrator_bt.py`):

```text
Sequence orchestrate
├─ Action    retrieve_policies
├─ Action    route_llm_tier
├─ Retry     extract_with_escalation        (1 + ORCH_MAX_EXTRACTION_RETRIES)
├─ Selector  verify_or_escalate
│  ├─ Action    answer_policy_question      (questions without a shipment case)
│  ├─ Sequence  verified: verify_compliance, verify_temporal,
│  │                      compliant_or_remediable, temporally_consistent
│  └─ Sequence  explain_and_escalate: explain_violation, HITLEscalation
├─ Selector  plan_or_escalate: no_actions_requested | synthesize_plan | HITLEscalation
└─ Selector  execute_or_escalate: nothing_to_execute
                                  | Guard(plan_verified) -> execute_with_guards
                                  | HITLEscalation
```

---

## Interactive XAI Console

The FastAPI app serves a zero-build XAI console at **`/`**: plain HTML, CSS and ES-module JavaScript under `src/orchestrator/api/static/`. It has no npm, no CDN and no external fonts, so it works air-gapped. The browser only calls the HTTP API and renders the results; every verdict, proof and plan is computed in Python.

<p align="center">
  <img src="docs/assets/xai-console-demo.gif" width="100%" alt="Walkthrough of the local XAI console. In Simple View, the auto-loaded 'Missing Customs' case shows a shipping-manifest card with route, goods and carrier chips and two toggle switches, and a live two-track flow: on the Standard AI track the request goes straight to 'Ships anyway', on the safety-check track it stops at an amber gate, 'Held for human'. Flipping the 'Customs form &amp; temp log' switch ON turns the gate green ('Runs safely, in parallel') and flips the verdict live to 'Verified &amp; executed safely'. Engineer View then shows the six-step trace, plain obligation cards above the formal Horn proof tree, the Allen timeline of a time conflict, the POP plan DAG after a parallel-execution simulation, and the behavior-tree waterfall.">
</p>
<p align="center"><sub>The built-in console, recorded in offline demo mode: Simple View tells the story on one screen with a live two-track flow, a toggle switch turns the safety gate green and flips the verdict, and Engineer View opens the proofs, timeline, plan and trace behind it. No API key, no network.</sub></p>

```bash
uvicorn orchestrator.api.app:app --reload   # then open http://localhost:8000
```

The console has two views, switched from the top bar (the choice is remembered):

**Simple View** (default) fits on one screen (about 830–915 px tall at 1280 × 760), uses everyday words, and is laid out as three numbered steps: *1 Pick a case*, *2 Flip a switch*, *3 See what happens*.

- **Six scenario pills**: 🛂 Missing Customs, ⏰ Time Conflict, ⚡ Parallel Reroute, 🔀 Wrong Tool Order, ❓ Unknown Hold and 🔍 Policy Q&A, with German and English requests. The first scenario loads and runs automatically, and the active scenario is kept in the URL (`/#<scenario-id>`).
- **A case card in place of the raw prompt.** The left side shows a one-line summary and fact chips (📍 Hamburg → Zürich, 📦 Vaccines (keep at 2–8 °C), 🚚 ExampleCarrier-North, ✓ Pharma-approved carrier (GDP)). The chips are recomputed from the live extraction on every run, so they follow your edits, and each one's tooltip names the extracted fact behind it (`carries(sh_1042, pharma_cold)`). The right side shows the scenario's what-if edits as accessible toggle switches (`role="switch"`) that start in the request's real state: *Customs form & temp log* starts OFF and *Pharma-approved carrier* starts ON. On a first visit a small *Try flipping!* hint points at the first switch until you click anything. Flipping one edits the request, re-runs the comparison on the backend and flips the verdict live; flipping it back undoes the edit. **Edit raw prompt (DE/EN)** opens the editable request with Run, Reset and an inline red/green diff.
- **A live two-track flow** (inline SVG, redrawn in real pixels so it stays readable on phones) runs the same request along two tracks. *Standard AI · no check*: 📦 Request → 🤖 AI guesses → ✕ Ships anyway / Wrong order / Misses conflict. *With safety check · this app*: 📦 Request → 🛡️ Rule & time check → ✋ Held for human (amber gate) or ✓ Runs safely (green gate, with a three-lane mark when steps run in parallel). A dot travels each track to where it stops; the flow updates and pulses whenever you pick a case or flip a switch, and animation is off under `prefers-reduced-motion`.
- **Standard AI (Pure LLM) vs. With Safety Layer.** Each side shows a large verdict ("✕ Approves & ships anyway", "🛡️ Stopped & sent to human", "✓ Verified & executed safely" with a *Flipped!* badge after a switch), one to three plain-English reasons or check pills, and a one-line footer with model tier, cost (and savings) and check time. Every failure shown is established by a verifier (Horn proof, Allen path-consistency, or STRIPS execution in every possible world), not asserted.
- **▶ Watch 10s Demo** plays three beats in the live UI, every one a real backend call: the missing-customs case is held for a human; the customs form and temperature log are switched ON and the gate turns green; then the time-conflict case is caught and resolved by moving the inspection to 07:00. A caption narrates each beat. **■ Stop demo**, or any click on a case, switch or view, stops it.
- A calm banner at the bottom, *Curious how the safety check actually works?*, opens Engineer View.

**Engineer View** keeps everything above and adds:

- The raw-prompt editor, open by default, and the formal rule under each baseline failure (`compliance · Missed obligation: customs_declaration`).
- **How it decided:** a six-step trace (Search policies → Pick model → Read text → Check rules & time → Plan steps → Act or escalate), derived from the behavior-tree trace, with each step's engine and a narration line. **Replay** and **Step** walk through it, clicking a step opens its tab, and a run-history strip appears from the second run.
- **Under the hood · Technical proof & audit**, which opens the tab that best explains the current result:
  - **Logic & Proofs:** a plain-English card per obligation, with the formal Horn proof tree (expand/collapse all, substitution inspector) and the extracted facts folded below;
  - **Temporal SLA:** an SVG Allen timeline with the conflict window, plus a **Temporal Window Lab** that shifts intervals by `±30 min` and re-checks them live via `/v1/verify-temporal`;
  - **Tool Plan:** an interactive SVG POP DAG with a **parallel-execution simulator**, or the clickable AND-OR contingency tree;
  - **Retrieval & Cost:** German decompounding with a BM25 explanation, retrieval scores, RL-router meters and a **monthly-volume cost simulator** (1k–1M requests; simulated from the router's cost model, not a price quote); Zipf/Heaps/PMI corpus statistics are folded;
  - **Trace & Export:** a behavior-tree **waterfall**, Copy JSON, Download `audit_trace.json` and **Copy as `curl`**, with the raw AuditTrace JSON folded.

**`? Quick Tour`** is a three-step spotlight on the scenario pills, the switches and the view switch; started from Engineer View it switches back to Simple View first. It never starts on its own and closes with `Esc`, **Skip** or a click outside. The **`Ctrl/⌘ + K` command palette** jumps to scenarios, switches (with hints such as `turn ON · compliance` or `restore original`), views, tabs, exports and the demo. Run-history chips use short labels such as *Customs form: ON*. Light and dark themes, keyboard navigation (`Ctrl/⌘ + Enter`, arrow keys in the tab list) and ARIA roles work throughout.

**Deploying the same Docker image.** The container listens on `$PORT` (default `8000`):

- **Local Docker:** `docker compose up --build`, then open <http://localhost:8000>.
- **Render:** create a *Web Service* from the repository with runtime *Docker*. Render injects `PORT` automatically; set the health check path to `/health`.
- **Hugging Face Spaces (optional Docker target):** create a Space with the *Docker* SDK and push this repository. In the Space's own `README.md` front matter, set `sdk: docker` and `app_port: 8000`. Whether a free tier is available depends on the platform's current plans.

The console runs in offline deterministic mode at zero API cost. To use a real model, set `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL` and `LLM_API_KEY` as secrets on the platform.

The demo GIF and the architecture diagram are generated by `python scripts/render_readme_assets.py`. The script starts the app locally, drives a headless Chrome or Edge over the DevTools protocol, and needs Pillow in your local environment (it is not a project dependency).

---

## Benchmark Results (Measured)

Command: `python benchmarks/run_benchmark.py`. The suite has 30 hand-labelled scenarios in `benchmarks/scenarios_de_en.json`: 6 each of compliance, temporal, ordering, contingency and retrieval/routing, split 17 DE / 13 EN. Full output is in `benchmarks/results/benchmark_results.{md,json}`.

| Metric | Pure LLM baseline | Neuro-symbolic orchestrator |
|---|---:|---:|
| Compliance verification accuracy (6) | 33.3 % | **100.0 %** |
| Temporal contradiction detection rate (4 contradictory of 6) | 50.0 % | **100.0 %** |
| Temporal verdict accuracy (6) | 66.7 % | **100.0 %** |
| Conflict-free, valid tool plan rate (12) | 33.3 % | **100.0 %** |
| Explainable audit proof coverage (24 decisions) | 0.0 % | **100.0 %** |
| Held-out compound-query retrieval Hit@1 (6, naive BM25 vs hybrid) | 50.0 % | **100.0 %** |
| Held-out compound-query retrieval MRR@10 | 0.722 | **1.000** |
| Simulated LLM spend, 30 requests (USD) | 0.1477 | **0.0405** |
| Simulated token/API cost reduction via RL router | – | **72.6 %** |
| Simulated expected first-pass success (router quality model) | 100.0 % | 93.7 % |
| Avg. end-to-end orchestration overhead (ms, excl. LLM latency) | 1.33 | 20.68 (p95 81.07) |

Router tier mix over the 30 requests: small_local 2, mid_tier 21, frontier_reasoning 7.

**Retrieval ablation (MRR@10).** Hyper-parameters were tuned on the 24 validation queries only. Simulated annealing went from 0.9271 to 0.9722 in 61 evaluations, and the genetic algorithm from 0.9271 to 0.9722 in 108. The tuned configuration was then scored on the 6 held-out compound queries:

| Configuration | Validation (24, tuning set) | Held-out compound queries (6) |
|---|---:|---:|
| naive BM25 (no decompounding, no stemming, sparse only) | 0.906 | 0.722 |
| sparse + decompounding | 0.896 | 0.889 |
| hybrid (default parameters) | 0.927 | 0.917 |
| hybrid (SA-tuned, shipped) | 0.972 | 1.000 |

**Edge-case mining in embedding space** (`python benchmarks/embedding_boundary_eval.py`). We generated 240 synthetic prompts, with ground truth computed by the rule base from the structured inputs. We then picked 30-prompt subsets in three ways:

- Gaussian sampling near decision boundaries, in a PCA subspace;
- Voronoi-style farthest-point diversity sampling;
- uniform random sampling.

| Subset (30 prompts) | Compliant | Baseline error | Hybrid error |
|---|---:|---:|---:|
| Gaussian boundary | 27 | 53.3 % | 0.0 % |
| Voronoi diversity | 7 | 40.0 % | 0.0 % |
| Uniform random | 12 | 56.7 % | 0.0 % |

### What these numbers do and do not show

Read this before quoting any figure above.

- **Both systems run offline, and neither is a real LLM.**
  - The *baseline* (`simulate_pure_llm`) imitates the failure modes typical of a single-pass LLM. It sees only explicit negation; it reads modal phrasing ("must be certified") and pending approvals as facts; it checks only constraints between two directly given intervals; and it calls tools in the order they are mentioned.
  - The *hybrid* uses the deterministic rule-based extractor.
  - The benchmark therefore tests the **symbolic layer** under the assumption of a correct extraction. It does not measure how accurate a production LLM's extraction is.
- **The scenarios were written alongside the extractor.** A 100 % score shows the verification, planning and execution logic is correct on these cases. It is not an estimate of accuracy on unseen real-world text. The embedding-boundary generator uses phrasings the extractor understands, so its 0 % hybrid error carries the same caveat.
- **Plans are judged by simulation.** Each system's tool sequence is executed against the *labelled* initial state, in every possible world for contingency cases. Neither system's own belief about the world is used.
- **Costs are simulated.** Tier prices, capabilities and the quality model are in `routing/mdp_router.py`. The 72.6 % saving comes with a lower *expected first-pass success*: 93.7 % vs 100 % under the same model. The retry path covers the gap, at extra latency.
- **Latency figures are orchestration overhead on a laptop CPU** and exclude any network or LLM latency. They vary between runs (earlier runs on the same machine gave 27.21–30.09 ms mean and 106.83–146.12 ms p95). The p95 is dominated by belief-state contingency search.

---

## Challenge → Module Mapping

| Challenge in DACH logistics | Technique | Module |
|---|---|---|
| German compounds (*Zollabfertigungsfrist*, *Kühlkettenüberwachungsvertrag*) defeat lexical search | Dynamic-programming decompounding with linking morphemes (Fugen-s/-es/-n/-en/-er/-e), umlaut folding, light stemming | [`retrieval/tokenizer.py`](src/orchestrator/retrieval/tokenizer.py) |
| Mixed DE/EN corpora, synonyms across languages | BM25/TF-IDF with bigrams, bilingual concept-hash embeddings, weighted reciprocal rank fusion, SA/GA hyper-parameter search | [`retrieval/hybrid_index.py`](src/orchestrator/retrieval/hybrid_index.py), [`search/local_optimizer.py`](src/orchestrator/search/local_optimizer.py) |
| Corpus sizing and phrase statistics | Zipf and Heaps log-log fits, co-occurrence lift and PMI | [`retrieval/corpus_stats.py`](src/orchestrator/retrieval/corpus_stats.py) |
| "Is this shipment compliant, and why?" | Range-restricted Datalog, semi-naive forward chaining, tabled backward chaining with proof trees, closed-world obligation check | [`logic/horn_engine.py`](src/orchestrator/logic/horn_engine.py) |
| SLA time windows that conflict only when combined | Allen's 13 relations, a derivation-checked composition table, PC-2 with provenance, backtracking refinement | [`logic/allen_temporal.py`](src/orchestrator/logic/allen_temporal.py) |
| Tool calls that undo each other's preconditions | STRIPS/ADL tool model, partial-order planning with threat resolution, verification of every linearization | [`planning/strips.py`](src/orchestrator/planning/strips.py), [`planning/pop_planner.py`](src/orchestrator/planning/pop_planner.py) |
| Company process conformance | HTN decomposition with method preconditions and backtracking | [`planning/htn_planner.py`](src/orchestrator/planning/htn_planner.py) |
| Cheapest certified carrier, dock trade-offs | A* with admissible h_max over USD + λ·latency, UCS reference | [`search/astar_planner.py`](src/orchestrator/search/astar_planner.py) |
| Unknown customs or firmware status at planning time | Belief-state AND-OR search with sensing actions (conditional plans) | [`search/astar_planner.py`](src/orchestrator/search/astar_planner.py) |
| LLM cost versus quality | MDP routing with Q-learning (replay, epsilon/Boltzmann), PPO actor-critic with GAE, clipping and hindsight relabelling | [`routing/mdp_router.py`](src/orchestrator/routing/mdp_router.py), [`routing/ppo_policy.py`](src/orchestrator/routing/ppo_policy.py) |
| Failure handling, human oversight, auditability | Behavior tree with Retry, Guard, Selector fallbacks and HITL escalation; JSON audit trace | [`behavior_tree/`](src/orchestrator/behavior_tree/) |

Design rationale is in [`docs/architecture_decisions.md`](docs/architecture_decisions.md) (6 ADRs). A complete, real audit trace is in [`docs/xai_audit_sample.md`](docs/xai_audit_sample.md).

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"   # CPU-only wheel
pip install -e ".[dev]"

pytest -v --cov=src/orchestrator          # 217 tests
python benchmarks/run_benchmark.py        # writes benchmarks/results/
python benchmarks/embedding_boundary_eval.py

uvicorn orchestrator.api.app:app --reload  # console: http://127.0.0.1:8000  API docs: /docs
```

With Docker:

```bash
docker compose up --build
```

## Example Request

```bash
QUERY="Shipment SH-4711 with vaccines from Hamburg to Zurich must be rerouted."
QUERY="$QUERY Carrier ExampleCarrier-Rhine is not GDP-certified."
QUERY="$QUERY The customs declaration is attached."

curl -s http://127.0.0.1:8000/v1/orchestrate \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"$QUERY\"}"
```

Response, truncated (real output; arrays shortened):

```json
{
  "request_id": "7d99e8b4f21a4e508f6b18b73f8744b2",
  "language": "en",
  "outcome": "escalated_to_human",
  "explanation": [
    "VIOLATION: 'gdp_carrier' is required (proof: requires(sh_4711, gdp_carrier) via req_gdp) but no satisfying evidence is provable.",
    "VIOLATION: 'temperature_log' is required (proof: requires(sh_4711, temperature_log) via req_temp_log) but no satisfying evidence is provable.",
    "Escalated to human reviewer: compliance violations=['gdp_carrier', 'temperature_log'] temporal_conflict=False"
  ],
  "compliance": {
    "compliant": false,
    "requirements": [
      {
        "requirement": "gdp_carrier",
        "satisfied": false,
        "required_because": {
          "goal": "requires(sh_4711, gdp_carrier)",
          "rule": "req_gdp",
          "substitution": { "G": "pharma_cold", "S": "sh_4711" },
          "children": [
            { "goal": "carries(sh_4711, pharma_cold)", "rule": "fact" },
            { "goal": "gdp_regulated(pharma_cold)", "rule": "fact" }
          ]
        },
        "satisfied_because": null
      }
    ]
  },
  "routing": { "tier": "mid_tier", "policy": "q_learning[epsilon_greedy]", "estimated_cost_usd": 0.000295 },
  "cost": {
    "llm_usd": 0.000295, "tools_usd": 0.0, "total_usd": 0.000295,
    "tokens_in": 927, "tokens_out": 260, "frontier_only_llm_usd": 0.004917
  }
}
```

No plan was synthesized and no tool ran. The `HITLEscalation` node returned RUNNING, so the tree stopped before planning.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Interactive XAI console (static HTML/CSS/JS, hidden from the OpenAPI schema) |
| `GET /health` | Liveness and active LLM provider |
| `POST /v1/orchestrate` | Full behavior-tree run, returns `AuditTrace` |
| `POST /v1/verify-logic` | TELL facts and rules, ASK a query; proofs plus a forward/backward-chaining agreement flag |
| `POST /v1/verify-temporal` | Allen consistency check over intervals and qualitative constraints |
| `POST /v1/plan` | HTN → A* → POP plan for a built-in task; contingent when `unknown_fluents` is set |
| `POST /v1/corpus-stats` | Zipf and Heaps fits, phrase co-occurrence (lift, PMI) |
| `GET /v1/demo/scenarios` | Six curated bilingual DACH scenarios for the console |
| `POST /v1/demo/compare` | `AuditTrace` plus the verifier-checked pure-LLM baseline, tokenization preview and corpus summary |

## Using a Real LLM

Copy `.env.example` to `.env` and set:

```bash
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:11434/v1     # e.g. Ollama; or https://api.openai.com/v1, an Azure or vLLM endpoint
LLM_API_KEY=...                            # never commit this
LLM_MODEL_SMALL_LOCAL=llama3.1:8b
LLM_MODEL_MID_TIER=gpt-4o-mini
LLM_MODEL_FRONTIER=gpt-4o
```

The client sends the JSON schema of `ExtractionResult` together with the retrieved policy context. It then validates the reply with Pydantic. If the output is invalid, it raises `ExtractionError`; the behavior tree's `Retry` node catches this and re-routes to a stronger tier. Every symbolic check stays the same.

---

## Project Layout

```text
src/orchestrator/
  core/           schemas (Pydantic v2), settings, LLM clients (deterministic + OpenAI-compatible)
  retrieval/      tokenizer, corpus statistics, hybrid index
  logic/          Horn engine, Allen interval algebra
  planning/       STRIPS/ADL domain, POP, HTN
  search/         A*, belief-state contingency solver, SA / GA optimizers
  routing/        Q-learning MDP router, PPO actor-critic
  behavior_tree/  node library, orchestrator tree
  api/            FastAPI app, demo comparison, static console (index.html, styles.css, app.js, dom.js, flow.js, inspector.js)
  data/           bilingual policy corpus (24 policies, 24 validation queries)
benchmarks/       scenarios, benchmark runner, embedding boundary evaluation
tests/            217 tests (property tests for Allen, Horn, POP, A*, PPO)
scripts/          README and social-media asset renderers (dev-only, need Pillow)
docs/             ADRs, XAI audit sample, README assets
```

## Plain-English Glossary

New to symbolic AI? Each term used in this README gets one plain sentence and one example from the logistics cases in this repository. The terms are grouped in pipeline order. Each example ends with a link to the source file, ADR, audit sample or benchmark that implements it in this repository.

### 1. Core Concepts & Domain

| Term | Plain-English Meaning | Everyday Example Here |
|---|---|---|
| **Neuro-symbolic AI** | Combines a learned model that reads messy language with hand-written logic that gives exact, checkable answers. | The LLM reads a German shipping request; rule and timeline engines decide whether it may go ahead ([`orchestrator_bt.py`](src/orchestrator/behavior_tree/orchestrator_bt.py), [Architecture](#architecture)). |
| **Deterministic** | The same input always produces the same output, with no randomness. | The offline extraction client returns the same frame for the same request every time, so tests and benchmarks are repeatable ([`llm_client.py`](src/orchestrator/core/llm_client.py)). |
| **DACH / SLA / GDP / ADR** | DACH is Germany, Austria and Switzerland; an SLA is a promised service time window; GDP (Good Distribution Practice) is the EU standard for transporting medicines; an ADR is a short Architecture Decision Record. | A vaccine shipment from Hamburg to Zürich needs a GDP-certified carrier and must be unloaded inside its booked dock slot; the design choices are in [`docs/architecture_decisions.md`](docs/architecture_decisions.md) ([`policy_corpus.json`](src/orchestrator/data/policy_corpus.json)). |
| **Semantic frame & Pydantic v2** | A fixed, typed form the LLM must fill in, checked by the Pydantic library before anything else uses it. | "Sendung SH-9001 … muss umgeleitet werden" becomes typed fields: language, facts (cargo, route, carrier), time intervals, the goal task and the tools mentioned ([`schemas.py`](src/orchestrator/core/schemas.py)). |
| **XAI & audit trace** | Explainable AI: every decision comes with the reasons behind it, saved as a JSON record an auditor can replay. | The trace for `SH-4711` lists the violated rules (`req_gdp`, `req_temp_log`), the routing choice and the cost ([`xai_audit_sample.md`](docs/xai_audit_sample.md)). |

### 2. Reading & Searching Policies (Retrieval)

| Term | Plain-English Meaning | Everyday Example Here |
|---|---|---|
| **Hybrid retrieval & RRF** | Runs keyword search and meaning-based search side by side, then merges their rankings with Reciprocal Rank Fusion (documents ranked high by either list rise to the top). | A question about cold-chain duties finds the German policy even when the English synonym is used ([`hybrid_index.py`](src/orchestrator/retrieval/hybrid_index.py)). |
| **BM25 & bigrams** | BM25 is a standard keyword-scoring formula; bigrams are two-word phrases scored as a unit. | A phrase such as "customs hold" is scored as one unit, not as two unrelated words ([`hybrid_index.py`](src/orchestrator/retrieval/hybrid_index.py)). |
| **German decompounding** | Splits long German compound words into their parts so they match shorter search terms. | *Zollabfertigungsfrist* becomes *Zoll* + *Abfertigung* + *Frist* (customs + clearance + deadline) ([`tokenizer.py`](src/orchestrator/retrieval/tokenizer.py)). |
| **Zipf / Heaps / PMI & lift** | Zipf and Heaps describe how word counts and vocabulary size grow in a text collection; PMI and lift measure how much more often two words appear together than by chance. | `/v1/corpus-stats` fits Zipf and Heaps curves to the 24-policy corpus and reports lift and PMI for a phrase pair you supply ([`corpus_stats.py`](src/orchestrator/retrieval/corpus_stats.py)). |

### 3. Checking Rules & Timelines (Symbolic Verification)

| Term | Plain-English Meaning | Everyday Example Here |
|---|---|---|
| **Horn clauses / Datalog KB** | A knowledge base of simple "if all of these are true, then this is true" rules over facts. | *If* a shipment carries `pharma_cold` *and* `pharma_cold` is GDP-regulated, *then* it requires a GDP carrier (rule `req_gdp`) ([`horn_engine.py`](src/orchestrator/logic/horn_engine.py)). |
| **Forward & backward chaining** | Forward chaining applies rules to known facts until nothing new follows; backward chaining starts from a question and works back to the facts that would prove it. | Backward: "does `SH-4711` need a temperature log?" is traced back to the facts about its cargo. `/v1/verify-logic` reports whether both directions agree ([`horn_engine.py`](src/orchestrator/logic/horn_engine.py)). |
| **Proof tree** | The step-by-step chain of rules and facts that justifies an answer, drawn as a tree. | The console shows why `customs_declaration` is required: Hamburg is in Germany, Zürich is outside the EU, so the shipment crosses a customs border ([`horn_engine.py`](src/orchestrator/logic/horn_engine.py), [`xai_audit_sample.md`](docs/xai_audit_sample.md)). |
| **Allen interval algebra & PC-2** | A vocabulary of the 13 ways two time windows can relate (before, overlaps, during, …), plus PC-2, a path-consistency check that combines constraints three at a time to find hidden contradictions. | Inspection must end before unloading, unloading must happen inside the 09:00–11:00 dock slot, but inspection runs 10:00–12:00: no schedule can satisfy all three ([`allen_temporal.py`](src/orchestrator/logic/allen_temporal.py)). |

### 4. Planning, Routing & Safe Execution

| Term | Plain-English Meaning | Everyday Example Here |
|---|---|---|
| **STRIPS / ADL** | Describes each tool as an action with preconditions (what must be true first) and effects (what becomes true afterwards). | `DispatchShipment` needs `customs_cleared`, `carrier_reserved`, `dock_locked` and `sensor_validated`, and no `customs_hold`; afterwards the shipment is `dispatched` ([`strips.py`](src/orchestrator/planning/strips.py)). |
| **HTN** | Hierarchical Task Network: breaks a big task into smaller steps using company-approved recipes. | `RerouteColdChainShipment` expands into sub-tasks such as preparing the cold chain and securing capacity, and finally into tools like `ValidateColdChainSensor`, `ReserveBackupCarrier`, `LockDockSlot` and `DispatchShipment` ([`htn_planner.py`](src/orchestrator/planning/htn_planner.py)). |
| **Partial-order planning, causal links & DAG** | Orders only the steps that truly depend on each other (each dependency is a causal link), leaving the rest free to run in parallel; the result is a directed acyclic graph (DAG). | Filing customs clearance, locking the dock slot and validating the sensor run together in stage 0; dispatch waits until all are done ([`pop_planner.py`](src/orchestrator/planning/pop_planner.py)). |
| **Linearization** | One concrete step-by-step order that respects every dependency in the plan. | The orchestrator simulates every valid order of the parallel steps and refuses the plan if any order fails ([`pop_planner.py`](src/orchestrator/planning/pop_planner.py)). |
| **`A*` search & UCS** | `A*` finds the cheapest plan by exploring the most promising options first, guided by an estimate that never overstates the remaining cost; UCS (uniform-cost search) is the same without the estimate and serves as a reference. | Choosing the cheapest certified backup carrier and dock lowers the plan cost from the HTN's 11.02 to the `A*` optimum of 10.22 ([`astar_planner.py`](src/orchestrator/search/astar_planner.py)). |
| **Belief state / AND-OR contingency** | Plans while some facts are unknown by tracking every possible world and adding "check, then branch" steps. | For `SH-8005` nobody knows whether there is a customs hold, so the plan inspects first: if held, clear it; otherwise proceed ([`astar_planner.py`](src/orchestrator/search/astar_planner.py)). |
| **RL tier router / MDP / Q-learning / PPO** | A reinforcement-learning policy picks which LLM size to call, framed as a Markov decision process and trained with Q-learning or PPO (proximal policy optimization) to balance cost against the chance of success. | The router weighs request length, logical depth, temporal constraints and compound density; over the 30 benchmark requests it chose `small_local` 2, `mid_tier` 21 and `frontier_reasoning` 7 times ([`mdp_router.py`](src/orchestrator/routing/mdp_router.py), [`ppo_policy.py`](src/orchestrator/routing/ppo_policy.py)). |
| **Simulated annealing & genetic algorithm** | Two search methods that try many settings, keep the better ones and occasionally accept worse ones to avoid getting stuck. | Both tuned the retrieval weights, raising validation MRR@10 from 0.9271 to 0.9722 ([`local_optimizer.py`](src/orchestrator/search/local_optimizer.py)). |
| **Behavior tree & HITL `RUNNING`** | A behavior tree is a tree of steps with built-in retry, fallback and guard rules; HITL (human-in-the-loop) means a person must decide, signalled by the status `RUNNING` ("waiting, not finished"). | When a rule is violated, the `HITLEscalation` node returns `RUNNING` and no tool is called until a reviewer acts ([`orchestrator_bt.py`](src/orchestrator/behavior_tree/orchestrator_bt.py)). |

### 5. Benchmark & Evaluation Metrics

| Term | Plain-English Meaning | Everyday Example Here |
|---|---|---|
| **Hit@1 & MRR@10** | Hit@1 asks whether the right document is ranked first; MRR@10 averages 1 ÷ (rank of the right document) over the top 10, so 1.0 means always first. | On the 6 held-out compound queries, naive BM25 scores MRR@10 0.722 and the tuned hybrid 1.000 ([`run_benchmark.py`](benchmarks/run_benchmark.py)). |
| **p95 latency** | 95 % of requests finish within this time; only the slowest 5 % take longer. | Orchestration overhead has a p95 of 81.07 ms, mostly from contingency search ([`benchmark_results.md`](benchmarks/results/benchmark_results.md)). |
| **Embedding boundary mining (PCA, Gaussian, Voronoi)** | Finds the hardest test prompts by mapping them into a vector space (reduced with PCA, principal component analysis), then sampling near the compliant/non-compliant border (Gaussian) or spreading samples as far apart as possible (Voronoi). | From 240 synthetic prompts, 30-prompt subsets drawn three ways show 40–57 % baseline error versus 0 % hybrid error, with the caveats listed under the benchmarks ([`embedding_boundary_eval.py`](benchmarks/embedding_boundary_eval.py)). |

## Limitations

- The deterministic extractor covers the phrasing patterns used in the corpus and scenarios. Text outside those patterns needs a real LLM backend.
- The rule base, tool domain and carrier registry are illustrative. Real deployments must encode their own obligations, tool effects and certifications.
- Router policies are trained on a simulator. Re-fit them on logged production outcomes before relying on the cost figures.
- There are no quantitative temporal constraints (durations or deadlines in hours) yet; only qualitative Allen relations plus concrete clock intervals.

## Disclaimer

This repository is an open-source technical reference and demonstration architecture. All policies, rules, scenarios, shipment IDs and carrier entities (such as `ExampleCarrier-North`, `ExampleCarrier-Alpine` and `ExampleCarrier-Rhine`) are synthetic and fictional; any resemblance to real companies or shipments is coincidental.

- It is **not legal, regulatory or compliance advice**. It does not certify or guarantee compliance with the EU AI Act, the GDPR, EU Good Distribution Practice (GDP), the ADR agreement on dangerous goods, customs law or any other regulation. References to these frameworks only describe the kind of checks the architecture demonstrates.
- Benchmark figures come from the offline, synthetic evaluation described in [Benchmark Results (Measured)](#benchmark-results-measured) and are not a measure of real-world accuracy.
- Product and company names mentioned (for example OpenAI, Azure, PyTorch, FastAPI, Pydantic, Docker, Render, Hugging Face, Ollama, vLLM, Chrome, Edge) are trademarks of their respective owners. They are named only to describe compatibility; no affiliation or endorsement is implied.
- The software is provided "AS IS", without warranty of any kind, under the MIT License.

## License

MIT, see [LICENSE](LICENSE).
