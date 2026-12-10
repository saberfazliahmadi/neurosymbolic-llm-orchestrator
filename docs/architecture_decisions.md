# Architecture Decision Records

These six records explain the main design choices behind the orchestrator. Each one states the problem in DACH logistics terms, the options considered, the decision and its consequences, including what it costs us. File and module names refer to `src/orchestrator/`.

---

## ADR-01: Horn clauses (Datalog) instead of full first-order logic for compliance rules

**Status:** accepted

### Context

Compliance obligations in cross-border logistics follow a fixed pattern: *if* a shipment has a certain property (crosses an EU external border, carries GDP-regulated goods, exceeds a value threshold), *then* it must have a certain piece of evidence (customs declaration, GDP-certified carrier, second approver). Auditors need to see **why** an obligation applies and **why** it is or is not met. The rule base has to answer the same query the same way every time, and it has to do so in milliseconds inside a request path.

### Options considered

1. **Full first-order logic with a resolution prover.** It can express everything, but it is only semi-decidable. A badly phrased rule can stop the prover from ever returning, and the proofs it produces (resolution refutations) are hard for a compliance officer to read.
2. **Description logic / OWL reasoner.** Strong for taxonomies. Rules that join several facts together (shipment → origin city → country → EU membership) are awkward to write.
3. **Function-free Horn clauses (Datalog) with closed-world negation applied at the query layer.** Every program terminates, all answers can be computed in polynomial time, and each answer comes with a derivation tree.

### Decision

We use Datalog (`logic/horn_engine.py`):

- **Rule validation.** Every rule must be *range-restricted*: every head variable also appears in the body. `KnowledgeBase.tell` rejects rules that are not, which guarantees that every derived fact is ground.
- **Forward chaining.** Semi-naive evaluation: each round joins only against the facts that were new in the previous round. This computes the full model.
- **Backward chaining.** Goal-directed proof search with *variant tabling* and fixpoint iteration. This makes it complete and terminating even for left-recursive and cyclic rules, where naive SLD resolution loops forever.
- **Compliance checking.** `requires/2` and `satisfied/2` are ordinary derived predicates. The check is *unmet = required and not provable as satisfied*, evaluated under the closed-world assumption, but only at the very end. Negation never appears inside rule bodies, so no stratification is needed.

### Consequences

- (+) Every verdict comes with a proof tree in the audit trace (`ProofNode`): rule name, variable bindings and leaf facts.
- (+) Forward and backward chaining are tested against each other: `tests/test_logic_and_allen.py` checks every derived atom and every open query.
- (−) There are no function symbols and no arithmetic in rule bodies. Numeric thresholds such as "≥ 10,000 EUR" are evaluated during extraction and passed in as unary facts (`high_value(sh_x)`).
- (−) Default reasoning and exceptions to exceptions are not supported. If they are ever needed, the next step would be stratified negation.

---

## ADR-02: Allen interval algebra for SLA and dock-slot constraints

**Status:** accepted

### Context

Service-level agreements are stated qualitatively: "unloading happens within the dock slot", "the customs inspection must not overlap with loading", "transit starts immediately after pickup". Often only some of the activities have clock times. A pure-LLM system checks each constraint locally, if it checks at all. It misses contradictions that only appear when two or three constraints are combined.

### Options considered

1. **Point algebra / simple temporal networks (STN).** Efficient. But disjunctive statements such as "not overlapping" (= before *or* after *or* meets *or* met-by) cannot be expressed without splitting the network into cases.
2. **A MILP or CP solver.** Very expressive. It brings in a heavy dependency, and when it fails it only says "infeasible", without naming the constraints responsible.
3. **Allen's 13 interval relations, with path consistency and backtracking on top.**

### Decision

`logic/allen_temporal.py` implements all 13 relations:

- **Composition table.** The 13×13 table is checked into the code as a literal. A unit test regenerates it from first principles, by enumerating every integer endpoint configuration of three intervals.
- **Concrete times.** Intervals with known times are turned into exact relations with `relation_between`.
- **Propagation.** PC-2 path consistency narrows every edge. Each narrowing records *which* input constraints caused it. When an edge becomes empty, the conflict report lists exactly the contributing SLA clauses.
- **Completeness.** Path consistency alone is incomplete for the full algebra. `solve()` adds a backtracking search with a node budget, used whenever propagation leaves disjunctions in place.

### Consequences

- (+) Contradictions that only appear across several constraints are detected, and the explanation names the clauses involved (see `docs/xai_audit_sample.md`).
- (+) The algebra properties are checked by tests: inverse symmetry of the table, the identity relation, and agreement with the derived table.
- (−) Durations ("at least 2 hours") are not represented. Quantitative bounds would need an STN layer next to the Allen network.
- (−) The exhaustive search is exponential in the worst case. It is bounded by `max_nodes`. If the budget runs out, the network is reported as *not proven consistent*, and the case escalates to a human instead of executing.

---

## ADR-03: HTN + partial-order planning instead of ReAct-style tool loops

**Status:** accepted

### Context

Exception handling chains tool calls whose effects interfere with each other. Two examples:

- **Invoice disputes.** Issuing a credit note closes the invoice, which the correction still needs. Correcting the invoice freezes the customs value, which releasing the customs hold still needs.
- **Sensor firmware.** A firmware update invalidates a sensor validation done earlier.

A ReAct loop picks the next tool greedily from the text it has seen so far. It has no model of what each tool deletes, so it cannot see that step 3 undoes the precondition of step 5.

### Options considered

1. **ReAct / plan-and-execute driven by the LLM.** Flexible, but there is no guarantee of correctness, and every step costs an extra LLM call.
2. **Classical forward state-space planning only.** Correct and cost-optimal, but the result is one rigid sequence. It gives no parallelism and no explanation of *why* steps are ordered as they are.
3. **HTN for conformance with company processes, plus POP for least-commitment ordering, both over a STRIPS/ADL action model.**

### Decision

- `planning/strips.py` models every tool with:
  - preconditions and negative preconditions;
  - add and delete effects;
  - inequality constraints;
  - cost in USD and latency;
  - for sensing actions, the fluent it observes.
- `planning/htn_planner.py` decomposes business tasks (`RerouteColdChainShipment`, `SettleInvoiceDispute`, …) using company methods, with method preconditions and backtracking. The result serves as the *process reference*.
- `planning/pop_planner.py` builds a partial-order plan with causal links. Threats are resolved by promotion or demotion. Parallel stages are computed with an interference check.
- Every linearization of the plan is simulated before execution: `PlanReport.all_linearizations_valid`. In the behavior tree, a `Guard` refuses to execute a plan that fails this check.

### Consequences

- (+) Interleaved goals are handled correctly. In the invoice case, both goal-by-goal orders fail, and only Release → Correct → Credit works (`tests/test_planning.py`).
- (+) Independent tool calls run in parallel stages. The causal links are themselves the explanation of the order.
- (−) The tool domain must be modelled by hand. A new tool needs a schema with honest effects.
- (−) POP search is exponential in the worst case. It is bounded by `planner_max_nodes`, and the plan vocabulary is limited to the actions A* has already chosen (ADR-04), which keeps it small.

---

## ADR-04: A* for cost-optimal bindings, plus AND-OR search for contingencies

**Status:** accepted

### Context

The same task can be carried out with different bindings. For example, there are three backup carriers with different prices, latencies and certifications. In addition, some facts are unknown when planning starts: is customs actually holding the shipment? Is the sensor firmware outdated?

### Options considered

1. **Let the LLM choose the bindings.** This cannot be audited and is not optimal.
2. **Greedy cheapest-first.** Sub-optimal when a cheap step forces expensive follow-up steps.
3. **A* with an admissible heuristic over the grounded STRIPS space, plus belief-state AND-OR search for the unknown facts.**

### Decision

- **Cost-optimal plan.** `search/astar_planner.py` runs graph A* with h_max, the delete-relaxation max-cost heuristic, which is admissible and consistent. The step cost is `cost_usd + λ · latency_s`, with λ set by `ORCH_LATENCY_WEIGHT_USD_PER_S`. Uniform-cost search is kept as the reference. Tests check on random domains that A* and UCS return the same cost and that h_max(s) ≤ h*(s).
- **Required certifications.** These filter which carriers are grounded at all, so the planner can never pick a non-certified carrier.
- **Unknown facts.** `BeliefStateContingencySolver` searches over sets of possible worlds. Sensing actions (`InspectCustomsStatus`, `ReadSensorFirmwareVersion`) split the belief state. The resulting `ConditionalPlan` reaches the goal in *every* world, and `execute_conditional` checks this per world.

### Consequences

- (+) Bindings are provably optimal for the stated cost model. The plan report shows the A* cost next to the HTN reference cost.
- (+) Uncertainty is handled explicitly. The plan contains an "inspect, then branch" step instead of guessing.
- (−) The number of possible worlds doubles with every unknown fact. This is acceptable for the 1–2 unknowns typical of a case, but not for dozens.
- (−) The costs are list prices from a model, not live quotes.

---

## ADR-05: Reinforcement-learned LLM tier routing (Q-learning, PPO)

**Status:** accepted

### Context

Most requests are routine and a small local model can extract them. A minority have deep logical or temporal structure and need a frontier model. Sending everything to the frontier tier is expensive. Fixed thresholds on query length do not capture what actually makes a query hard. Failed extractions are caught by validation and retried, and a retry should move to a stronger tier.

### Options considered

1. **Always use the frontier tier.** Simple, but the most expensive option.
2. **A hand-written difficulty threshold.** Brittle, and it does not learn from how retries turn out.
3. **Treat routing as an MDP and learn the policy:**
   - state: discretized complexity features plus the attempt number;
   - action: which tier to call;
   - reward: success minus price, latency and retry penalties.

### Decision

- **Default router.** `routing/mdp_router.py` uses tabular Q-learning over 108 states, with a replay buffer and either epsilon-greedy or Boltzmann exploration. It is trained offline on a stochastic simulator of tier quality, price and latency. The attempt number is part of the state, so the policy learns when to escalate.
- **Alternative router.** `routing/ppo_policy.py` is a PPO actor-critic over continuous features. It uses:
  - GAE advantages, a clipped surrogate loss and an entropy bonus;
  - hindsight relabelling: failed attempts are also used as successes for the quality level they actually reached.

  It trains in about 1.6 s on a laptop CPU (25 iterations of 512 steps). Rollouts are collected from 32 parallel episode streams with batched forward passes. The test suite enforces a wall-clock budget: 5 s locally, 20 s when `CI` is set, so shared runners do not flake.
- **Retries.** The behavior tree's `Retry` node asks the router again with `attempt + 1` after every failed validation.

### Consequences

- (+) Simulated LLM spend over the 30 benchmark requests drops by 72.6 % compared with frontier-only. These are simulated prices; see the README.
- (−) This saving comes at a cost to quality: the expected first-pass success under the simulator's quality model falls from 100.0 % to 93.7 %. The retry path absorbs the failures, at extra latency.
- (−) The policy is only as good as the simulator. In production it must be re-fitted on logged outcomes (state, tier, verified success, cost). The interfaces are the same.

---

## ADR-06: Behavior trees instead of linear chains for orchestration

**Status:** accepted

### Context

The pipeline has to handle several situations:

- extraction fails and must be retried at another tier;
- a compliance violation that a plan can fix (a missing customs filing becomes a plan goal) versus one it cannot (wrong carrier certification);
- temporal conflicts;
- a planner that finds no plan;
- tool calls that fail at runtime.

A linear chain (prompt → tool → tool) either ignores these cases or turns into nested `if` statements that nobody can audit.

### Options considered

1. **A linear LCEL-style chain with try/except.** Easy to start with. The error paths are implicit and hard to audit.
2. **A finite-state machine.** Explicit, but adding a state means rewiring the transitions around it.
3. **A behavior tree** with Sequence, Selector, Condition, Action, Guard, Retry and a Human-in-the-Loop escalation node.

### Decision

`behavior_tree/nodes.py` provides the node types, and every tick is traced. `behavior_tree/orchestrator_bt.py` builds the tree. Its top-level steps run in this order:

1. Retrieve policies.
2. Route to an LLM tier.
3. Extract, inside `Retry`, escalating the tier on each retry.
4. *Verify or escalate*: answer policy questions directly; otherwise verify compliance and temporal consistency, or explain the violation and escalate to a human.
5. *Plan or escalate*.
6. *Execute or escalate*: a `Guard` admits only plans whose every linearization is valid. If a tool fails at runtime, the same action is retried with a different binding (for example, another certified carrier) before escalating.

`HITLEscalation` returns **RUNNING**, not SUCCESS. Any parent `Sequence` therefore stops, and no downstream tool can run until a human resumes the case.

### Consequences

- (+) Every outcome has a structural cause in the audit trace: `executed`, `escalated_to_human`, `rejected` or `failed`. The trace shows exactly which node decided it.
- (+) New behaviour is a local change. Remediable violations and policy-question answering were each added as one node.
- (−) A tree holds less implicit state than a chain. Shared data lives on an explicit `Blackboard`, which tests have to build.
- (−) Ticks run synchronously. Long-running tools would need an asynchronous node type that returns RUNNING and is ticked again later.
