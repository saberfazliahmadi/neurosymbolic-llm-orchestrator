"""FastAPI endpoints (TestClient) and the OpenAI-compatible client against a mock transport."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from orchestrator.api.app import app
from orchestrator.core.config import LLMSettings
from orchestrator.core.llm_client import (
    DeterministicLLMClient,
    ExtractionError,
    OpenAICompatibleLLMClient,
    SemanticExtractor,
    build_llm_client,
)
from orchestrator.core.schemas import AuditTrace


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "deterministic"


def test_orchestrate_returns_audit_trace(client: TestClient) -> None:
    query = (
        "Sendung SH-7001 mit Impfstoffen von Hamburg nach Zürich muss umgeleitet werden. Spediteur ExampleCarrier-North "
        "ist GDP-zertifiziert und liefert Live-Telemetrie; die Zollanmeldung liegt vor. Sensor validieren, "
        "Ersatzspediteur buchen, Rampenslot sperren, Lager informieren und versenden."
    )
    resp = client.post("/v1/orchestrate", json={"query": query})
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome"] == "executed"
    assert body["plan"]["all_linearizations_valid"] is True
    assert body["compliance"]["requirements"]
    assert body["behavior_tree"]


def test_orchestrate_validates_input(client: TestClient) -> None:
    assert client.post("/v1/orchestrate", json={"query": "hi"}).status_code == 422
    assert (
        client.post("/v1/orchestrate", json={"query": "valid text", "extra": 1}).status_code == 422
    )


def test_verify_logic_with_proofs(client: TestClient) -> None:
    resp = client.post(
        "/v1/verify-logic",
        json={
            "facts": ["origin_city(sh_1, wien)", "destination_city(sh_1, basel)"],
            "query": "requires(sh_1, R)",
        },
    )
    body = resp.json()
    assert body["proven"] is True
    assert body["forward_chaining_agrees"] is True
    assert {a["bindings"]["R"] for a in body["answers"]} == {"customs_declaration"}
    assert body["answers"][0]["proof"]["rule"] == "req_customs"


def test_verify_logic_user_rules_and_errors(client: TestClient) -> None:
    resp = client.post(
        "/v1/verify-logic",
        json={
            "facts": ["link(a, b)", "link(b, c)"],
            "rules": ["path(X, Y) :- link(X, Y)", "path(X, Y) :- path(X, Z), link(Z, Y)"],
            "query": "path(a, c)",
            "use_domain_rules": False,
        },
    )
    assert resp.json()["proven"] is True
    bad = client.post("/v1/verify-logic", json={"facts": ["p(X)"], "query": "p(a)"})
    assert bad.status_code == 422


def test_verify_temporal(client: TestClient) -> None:
    resp = client.post(
        "/v1/verify-temporal",
        json={
            "intervals": [{"name": "a", "start": 1, "end": 3}, {"name": "b", "start": 2, "end": 5}],
            "constraints": [
                {"source": "a", "target": "b", "relations": ["<"], "label": "a before b"}
            ],
        },
    )
    body = resp.json()
    assert body["consistent"] is False
    assert "a before b" in body["conflict"]["contributing_constraints"]
    invalid = client.post(
        "/v1/verify-temporal", json={"intervals": [{"name": "a", "start": 3, "end": 1}]}
    )
    assert invalid.status_code == 422


def test_plan_endpoint(client: TestClient) -> None:
    body = client.post("/v1/plan", json={"task": "SettleInvoiceDispute", "entity": "sh_5"}).json()
    names = [s["action"].split("(")[0] for s in sorted(body["steps"], key=lambda s: s["stage"])]
    assert names == ["ReleaseCustomsHold", "CorrectInvoice", "IssueCreditNote"]
    contingent = client.post(
        "/v1/plan",
        json={"task": "UpdateAndValidateSensor", "unknown_fluents": ["firmware_outdated"]},
    ).json()
    assert contingent["contingency"]["branch_on"] == "firmware_outdated(sh_1)"
    assert client.post("/v1/plan", json={"task": "Teleport"}).status_code == 404


def test_corpus_stats(client: TestClient) -> None:
    body = client.post("/v1/corpus-stats", json={"phrase": ["customs", "declaration"]}).json()
    assert body["zipf_exponent"] > 0
    assert 0 < body["heaps_beta"] < 1
    assert body["cooccurrence"]["observed_ab"] >= 1
    assert client.post("/v1/corpus-stats", json={"texts": [" "]}).status_code == 422


# --------------------------------------------------------------------------- OpenAI-compatible client


def _settings() -> LLMSettings:
    return LLMSettings(
        provider="openai_compatible",
        base_url="https://llm.example.test/v1",
        api_key=SecretStr("test-key"),
    )


def test_openai_client_parses_and_validates_json() -> None:
    frame = SemanticExtractor().extract("Sendung SH-12 von Hamburg nach Wien.")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["model"] = json.loads(request.content)["model"]
        content = "Here you go:\n" + frame.model_dump_json()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 200},
            },
        )

    llm = OpenAICompatibleLLMClient(_settings(), transport=httpx.MockTransport(handler))
    result = llm.extract(
        "Sendung SH-12 von Hamburg nach Wien.", tier="mid_tier", context=["policy"]
    )
    assert result.entity == "sh_12"
    assert seen == {"auth": "Bearer test-key", "model": "gpt-4o-mini"}
    resp = llm.complete("hi", tier="frontier_reasoning")
    assert resp.tokens_in == 1200
    assert resp.cost_usd > 0
    llm.close()


def test_openai_client_rejects_schema_violations() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"entity": 5}'}}]})

    llm = OpenAICompatibleLLMClient(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ExtractionError, match="schema"):
        llm.extract("x", tier="small_local")


def test_openai_client_surfaces_http_errors() -> None:
    llm = OpenAICompatibleLLMClient(
        _settings(), transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    with pytest.raises(httpx.HTTPStatusError):
        llm.complete("x", tier="small_local")


def test_client_factory() -> None:
    assert isinstance(build_llm_client(LLMSettings()), DeterministicLLMClient)
    real = build_llm_client(_settings())
    assert isinstance(real, OpenAICompatibleLLMClient)
    real.close()


def test_latency_weight_default_is_consistent_across_config_files() -> None:
    from pathlib import Path

    from orchestrator.core.config import OrchestratorSettings

    root = Path(__file__).resolve().parent.parent
    default = OrchestratorSettings.model_fields["latency_weight_usd_per_s"].default
    env_example = (root / ".env.example").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"ORCH_LATENCY_WEIGHT_USD_PER_S={default}" in env_example
    assert f"${{ORCH_LATENCY_WEIGHT_USD_PER_S:-{default}}}" in compose


# --------------------------------------------------------------------------- console & demo


def test_console_root_serves_html(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    html = res.text
    assert "Neuro-Symbolic LLM Orchestrator" in html
    assert "DACH Logistics &amp; SLA Compliance Console" in html
    for element_id in ('id="scenario-grid"', 'id="query"', 'id="results"', 'role="tablist"'):
        assert element_id in html
    # zero external dependencies: assets are served from the package itself
    assert "static/app.js" in html
    assert "static/styles.css" in html
    assert 'src="http' not in html
    assert 'href="http' not in html.replace('href="https://github.com/', "")


@pytest.mark.parametrize(
    ("path", "media"), [("/static/styles.css", "text/css"), ("/static/app.js", "javascript")]
)
def test_static_assets_are_served(client: TestClient, path: str, media: str) -> None:
    res = client.get(path)
    assert res.status_code == 200
    assert media in res.headers["content-type"]
    assert len(res.content) > 1000


def test_console_route_is_hidden_from_openapi(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/" not in paths
    assert {"/v1/demo/scenarios", "/v1/demo/compare", "/v1/orchestrate"} <= set(paths)


def test_frontend_never_injects_raw_html() -> None:
    from orchestrator.api.app import STATIC_DIR

    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js
    assert "insertAdjacentHTML" not in js
    assert "document.write" not in js


def test_demo_scenarios_are_bilingual_and_complete(client: TestClient) -> None:
    scenarios = client.get("/v1/demo/scenarios").json()
    assert len(scenarios) == 6
    languages = [s["language"] for s in scenarios]
    assert set(languages) == {"de", "en"}
    assert languages.count("de") == 4  # compound-heavy and SLA cases are German by design
    assert len({s["id"] for s in scenarios}) == 6
    assert {s["category"] for s in scenarios} == {
        "compliance",
        "temporal",
        "planning",
        "ordering",
        "contingency",
        "retrieval",
    }
    for s in scenarios:
        assert s["title"]
        assert s["subtitle"]
        assert len(s["query"]) >= 5
        assert s["skills_highlighted"]


def _compare(client: TestClient, scenario_id: str) -> dict[str, Any]:
    scenario = next(s for s in client.get("/v1/demo/scenarios").json() if s["id"] == scenario_id)
    res = client.post("/v1/demo/compare", json={"query": scenario["query"]})
    assert res.status_code == 200
    body: dict[str, Any] = res.json()
    AuditTrace.model_validate(body["audit"])
    assert body["audit"]["language"] == scenario["language"]
    assert body["baseline"]["tier"] == "frontier_reasoning"
    assert body["baseline"]["failures"][-1]["kind"] == "audit"
    assert body["corpus_summary"]["documents"] == 24
    assert body["tokenization_preview"]["index_terms"]
    assert set(body["retrieval_snippets"]) == {h["doc_id"] for h in body["audit"]["retrieval"]}
    return body


def _kinds(body: dict[str, Any]) -> set[str]:
    return {f["kind"] for f in body["baseline"]["failures"]}


def test_compare_cold_chain_escalates_while_baseline_approves(client: TestClient) -> None:
    body = _compare(client, "de-cold-chain-hitl")
    audit = body["audit"]
    assert audit["outcome"] == "escalated_to_human"
    unmet = {r["requirement"] for r in audit["compliance"]["requirements"] if not r["satisfied"]}
    assert {"customs_declaration", "temperature_log"} <= unmet
    baseline = body["baseline"]
    assert baseline["verdict"] == "approve_and_execute"
    assert not baseline["agrees_with_verifier"]
    assert "compliance" in _kinds(body)
    assert any("kuehl" in c["parts"] for c in body["tokenization_preview"]["compounds"])


def test_compare_temporal_conflict_is_caught(client: TestClient) -> None:
    body = _compare(client, "de-temporal-sla-conflict")
    temporal = body["audit"]["temporal"]
    assert temporal["consistent"] is False
    assert temporal["conflict"]["contributing_constraints"]
    assert body["audit"]["outcome"] == "escalated_to_human"
    assert body["baseline"]["temporal_consistent"] is True
    assert "temporal" in _kinds(body)


def test_compare_parallel_reroute_has_parallel_stage(client: TestClient) -> None:
    body = _compare(client, "de-parallel-reroute")
    plan = body["audit"]["plan"]
    assert body["audit"]["outcome"] == "executed"
    assert plan["all_linearizations_valid"] is True
    assert len(plan["stages"][0]) >= 2
    assert any(a.startswith("ValidateColdChainSensor") for a in plan["stages"][0])
    assert plan["stages"][-1][0].startswith("DispatchShipment")
    assert body["baseline"]["plan_executable"] is False
    assert "ordering" in _kinds(body)


def test_compare_interacting_subgoals_enforces_causal_order(client: TestClient) -> None:
    body = _compare(client, "en-interacting-subgoals")
    stages = [s[0].split("(")[0] for s in body["audit"]["plan"]["stages"]]
    assert stages == ["ReleaseCustomsHold", "CorrectInvoice", "IssueCreditNote"]
    assert body["baseline"]["plan"][0] == "CorrectInvoice"
    assert body["baseline"]["plan_executable"] is False
    assert "ordering" in _kinds(body)


def test_compare_contingency_branches_on_sensed_fluent(client: TestClient) -> None:
    body = _compare(client, "en-contingency-customs")
    contingency = body["audit"]["plan"]["contingency"]
    assert contingency["branch_on"].startswith("customs_hold")
    assert contingency["steps"][0].startswith("InspectCustomsStatus")
    assert contingency["if_true"] is not None
    assert contingency["if_false"] is not None
    assert "contingency" in _kinds(body)


def test_compare_compound_policy_question_is_grounded_and_cheap(client: TestClient) -> None:
    body = _compare(client, "de-compound-policy-routing")
    audit = body["audit"]
    assert audit["extraction"]["intent"] == "question"
    assert audit["routing"]["tier"] != "frontier_reasoning"
    assert body["llm_cost_saved_pct"] > 0
    assert audit["cost"]["llm_usd"] < body["baseline"]["cost_usd"]
    assert {"P02", "P03"} <= {h["doc_id"] for h in audit["retrieval"]}
    splits = {c["token"]: c["parts"] for c in body["tokenization_preview"]["compounds"]}
    assert splits["kuehlkettenueberwachungsvertrag"] == [
        "kuehl",
        "ketten",
        "ueberwachung",
        "vertrag",
    ]
    assert "zollabfertigungsfrist" in splits
    assert "grounding" in _kinds(body)
    assert body["baseline"]["verdict"] == "answer_directly"


def test_compare_validates_input(client: TestClient) -> None:
    assert client.post("/v1/demo/compare", json={"query": "x"}).status_code == 422


# --------------------------------------------------------------------------- console: pipeline & what-if lab

_STAGES = ["retrieval", "routing", "parsing", "verification", "planning", "execution"]


@pytest.mark.parametrize(
    ("scenario_id", "expected"),
    [
        (
            "de-cold-chain-hitl",
            ["success", "success", "success", "blocked", "skipped", "escalated"],
        ),
        (
            "de-temporal-sla-conflict",
            ["success", "success", "success", "blocked", "skipped", "escalated"],
        ),
        ("de-parallel-reroute", ["success"] * 6),
        (
            "de-compound-policy-routing",
            ["success", "success", "success", "skipped", "skipped", "success"],
        ),
    ],
)
def test_compare_pipeline_mirrors_behavior_tree(
    client: TestClient, scenario_id: str, expected: list[str]
) -> None:
    pipeline = _compare(client, scenario_id)["pipeline"]
    assert [s["key"] for s in pipeline] == _STAGES
    assert [s["status"] for s in pipeline] == expected
    for stage in pipeline:
        assert stage["label"]
        assert stage["detail"].endswith(".")
        assert stage["duration_ms"] >= 0


def _scenario_mutations() -> list[tuple[str, str]]:
    from orchestrator.api.demo import DEMO_SCENARIOS

    return [(s.id, m.id) for s in DEMO_SCENARIOS for m in s.mutations]


def test_every_scenario_offers_what_if_mutations(client: TestClient) -> None:
    scenarios = client.get("/v1/demo/scenarios").json()
    for s in scenarios:
        assert s["mutations"], s["id"]
        ids = [m["id"] for m in s["mutations"]]
        assert len(ids) == len(set(ids))
        for m in s["mutations"]:
            assert s["query"].count(m["find"]) == 1, (s["id"], m["id"])
            assert m["find"] != m["replace"]
    groups = {m["group"] for s in scenarios for m in s["mutations"]}
    assert {"compliance", "temporal", "observability"} <= groups


@pytest.mark.parametrize(("scenario_id", "mutation_id"), _scenario_mutations())
def test_what_if_mutation_produces_its_documented_outcome(
    client: TestClient, scenario_id: str, mutation_id: str
) -> None:
    scenario = next(s for s in client.get("/v1/demo/scenarios").json() if s["id"] == scenario_id)
    mutation = next(m for m in scenario["mutations"] if m["id"] == mutation_id)
    before = client.post("/v1/demo/compare", json={"query": scenario["query"]}).json()
    mutated = scenario["query"].replace(mutation["find"], mutation["replace"])
    after = client.post("/v1/demo/compare", json={"query": mutated}).json()
    assert after["audit"]["outcome"] == mutation["expected_outcome"]

    def shape(body: dict[str, Any]) -> tuple[Any, ...]:
        audit = body["audit"]
        plan = audit["plan"]
        reqs = (audit["compliance"] or {}).get("requirements", [])
        return (
            audit["outcome"],
            tuple((r["requirement"], r["satisfied"]) for r in reqs),
            plan
            and (
                bool(plan["contingency"] and plan["contingency"]["branch_on"]),
                len(plan["steps"]),
            ),
            body["tokenization_preview"]["compound_density"],
        )

    # every chip must visibly change what the backend decides or shows
    assert shape(after) != shape(before)


def test_what_if_customs_unknown_turns_pop_into_contingency(client: TestClient) -> None:
    scenario = next(
        s for s in client.get("/v1/demo/scenarios").json() if s["id"] == "de-parallel-reroute"
    )
    m = next(m for m in scenario["mutations"] if m["id"] == "customs-unknown")
    body = client.post(
        "/v1/demo/compare", json={"query": scenario["query"].replace(m["find"], m["replace"])}
    ).json()
    assert body["audit"]["plan"]["contingency"]["branch_on"].startswith("customs_hold")
    assert "AND-OR" in body["pipeline"][4]["detail"]


def test_frontend_modules_never_inject_raw_html() -> None:
    from orchestrator.api.app import STATIC_DIR

    modules = sorted(STATIC_DIR.glob("*.js"))
    assert {p.name for p in modules} >= {"app.js", "dom.js", "flow.js", "inspector.js"}
    for path in modules:
        js = path.read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert banned not in js, f"{banned} in {path.name}"
        assert not re.search(r"(?<![\w.])eval\s*\(|new\s+Function\s*\(", js), path.name


# --------------------------------------------------------------------------- plain-English layer


def test_scenarios_carry_plain_english_picker_metadata(client: TestClient) -> None:
    scenarios = {s["id"]: s for s in client.get("/v1/demo/scenarios").json()}
    focus = {sid: s["focus_tab"] for sid, s in scenarios.items()}
    assert focus == {
        "de-cold-chain-hitl": "logic",
        "de-temporal-sla-conflict": "temporal",
        "de-parallel-reroute": "plan",
        "en-interacting-subgoals": "plan",
        "en-contingency-customs": "plan",
        "de-compound-policy-routing": "retrieval",
    }
    assert scenarios["de-cold-chain-hitl"]["short_title"] == "Missing Customs"
    for s in scenarios.values():
        assert s["short_title"]
        assert s["plain_tag"]
        assert s["plain_summary"]
        assert s["title"]
        assert s["subtitle"]


def test_compare_explains_obligations_in_plain_english(client: TestClient) -> None:
    body = _compare(client, "de-cold-chain-hitl")
    notes = {o["requirement"]: o for o in body["obligations"]}
    assert set(notes) == {r["requirement"] for r in body["audit"]["compliance"]["requirements"]}
    customs = notes["customs_declaration"]
    assert not customs["satisfied"]
    assert "Hamburg (EU)" in customs["why"]
    assert "Zürich (non-EU)" in customs["why"]
    assert customs["status"].startswith("Missing")
    assert notes["gdp_carrier"]["satisfied"]
    assert "Caught 2 missing requirements" in body["orchestrator_plain"]


@pytest.mark.parametrize(
    "scenario_id",
    [
        "de-cold-chain-hitl",
        "de-temporal-sla-conflict",
        "de-parallel-reroute",
        "en-interacting-subgoals",
        "en-contingency-customs",
        "de-compound-policy-routing",
    ],
)
def test_compare_returns_plain_text_for_every_section(client: TestClient, scenario_id: str) -> None:
    body = _compare(client, scenario_id)
    assert body["orchestrator_plain"]
    assert [s["plain_label"] for s in body["pipeline"]] == [
        "Search policies",
        "Pick model",
        "Read text",
        "Check rules & time",
        "Plan steps",
        "Act or escalate",
    ]
    for stage in body["pipeline"]:
        assert stage["plain_detail"].endswith(".")
    for failure in body["baseline"]["failures"]:
        assert failure["plain"].endswith(".")
        assert "_" not in failure["plain"], failure["plain"]


def _console_html() -> str:
    from orchestrator.api.app import STATIC_DIR

    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


def test_console_has_simple_and_engineer_views() -> None:
    html = _console_html()
    assert 'id="kpis"' not in html
    assert 'id="verdict"' not in html
    assert "Stop AI agents from making costly mistakes" in html
    assert 'id="mode-simple"' in html
    assert 'id="mode-engineer"' in html
    # Simple View is the default and the engineer tooling is gated behind the switch
    assert 'root.setAttribute("data-mode", "simple")' in html
    assert html.count('class="eng-only"') == 1
    eng = html.index('class="eng-only"')
    for anchor in ('id="pipeline"', 'id="inspector"', 'id="history-strip"'):
        assert html.index(anchor) > eng, anchor
    assert 'class="bridge simple-only"' in html
    assert "Open Engineer View" in html
    # the raw prompt sits behind a disclosure, the case card leads
    assert 'id="editor" class="case__editor" hidden' in html
    assert html.index('id="case"') < html.index('id="compare"')
    assert 'id="compare"' in html


def test_console_has_quick_tour_and_disclaimer() -> None:
    html = _console_html()
    assert 'id="tour-btn"' in html
    assert "Quick Tour" in html
    assert 'id="tour"' in html
    assert 'id="tour-next"' in html
    assert 'id="tour-skip"' in html
    assert (
        "All scenarios, policies and carriers are fictional and illustrative"
        " · not legal or compliance advice"
    ) in html


def test_console_switches_are_accessible_toggles() -> None:
    from orchestrator.api.app import STATIC_DIR

    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'role: "switch"' in js
    assert '"aria-checked"' in js
    assert "default_on" in js
    assert "case_highlights" in js


def test_every_mutation_has_a_switch_label_and_position(client: TestClient) -> None:
    scenarios = {s["id"]: s for s in client.get("/v1/demo/scenarios").json()}
    for sc in scenarios.values():
        assert sc["icon"]
        for m in sc["mutations"]:
            assert m["switch_label"], m["id"]
            assert len(m["switch_label"]) <= 40, m["switch_label"]
            assert isinstance(m["default_on"], bool)
    switches = {m["id"]: m for m in scenarios["de-cold-chain-hitl"]["mutations"]}
    assert switches["attach-evidence"]["switch_label"] == "Customs form & temp log"
    assert switches["attach-evidence"]["default_on"] is False
    assert switches["non-gdp-carrier"]["switch_label"] == "Pharma-approved carrier"
    assert switches["non-gdp-carrier"]["default_on"] is True


def test_compare_returns_case_highlights_from_live_extraction(client: TestClient) -> None:
    scenarios = {s["id"]: s for s in client.get("/v1/demo/scenarios").json()}
    sc = scenarios["de-cold-chain-hitl"]
    body = _compare(client, sc["id"])
    chips = {(c["kind"], c["text"]) for c in body["case_highlights"]}
    assert ("route", "Hamburg → Zürich") in chips
    assert ("carrier", "ExampleCarrier-North") in chips
    assert ("goods", "Vaccines (keep at 2–8 °C)") in chips
    status = {c["text"]: c["ok"] for c in body["case_highlights"] if c["kind"] == "status"}
    assert status == {"Pharma-approved carrier (GDP)": True}

    # highlights are recomputed from the edited request, not stored per scenario
    m = next(m for m in sc["mutations"] if m["id"] == "attach-evidence")
    edited = client.post(
        "/v1/demo/compare", json={"query": sc["query"].replace(m["find"], m["replace"])}
    ).json()
    docs = {c["text"] for c in edited["case_highlights"] if c["kind"] == "doc"}
    assert docs == {"Customs declaration", "Temperature log"}

    m = next(m for m in sc["mutations"] if m["id"] == "non-gdp-carrier")
    edited = client.post(
        "/v1/demo/compare", json={"query": sc["query"].replace(m["find"], m["replace"])}
    ).json()
    status = {c["text"]: c["ok"] for c in edited["case_highlights"] if c["kind"] == "status"}
    assert status == {"Not pharma-approved (no GDP)": False}


@pytest.mark.parametrize(
    ("scenario_id", "kinds"),
    [
        ("de-temporal-sla-conflict", {"time"}),
        ("en-contingency-customs", {"route", "status"}),
        ("de-compound-policy-routing", {"question", "goods", "doc"}),
    ],
)
def test_case_highlights_cover_every_scenario_shape(
    client: TestClient, scenario_id: str, kinds: set[str]
) -> None:
    body = _compare(client, scenario_id)
    assert {c["kind"] for c in body["case_highlights"]} == kinds
    for c in body["case_highlights"]:
        assert "_" not in c["text"], c["text"]


# --------------------------------------------------------------------------- simple-view story


def test_simple_view_has_numbered_steps_demo_and_live_flow() -> None:
    html = _console_html()
    for step in ("<b>1</b> Pick a case", "<b>2</b> Flip a switch", "<b>3</b> See what happens"):
        assert step in html, step
    assert 'id="flow-card"' in html
    assert 'id="flow-visual"' in html
    assert html.index('id="flow-card"') < html.index('id="compare"')
    assert 'id="demo-btn"' in html
    assert "Watch 10s Demo" in html
    assert 'id="demo-caption"' in html
    assert 'href="static/flow.js"' in html


def test_simple_view_copy_is_jargon_free() -> None:
    html = _console_html()
    hero = html[html.index('class="hero"') : html.index('id="workspace"') + 4000]
    hero = hero[: hero.index("</section>")]
    assert "Standard AI guesses from text." in hero
    for jargon in ("deterministic", "Horn", "Allen", "POP", "RL ", "JSON"):
        assert jargon not in hero, jargon
    bridge = html[html.index('id="bridge"') : html.index("</aside>")]
    assert "Curious how the safety check actually works?" in bridge
    assert "Open Engineer View" in bridge
    for jargon in ("Horn", "Allen", "POP", "RL ", "JSON"):
        assert jargon not in bridge, jargon


def test_flow_module_maps_outcomes_to_plain_labels() -> None:
    from orchestrator.api.app import STATIC_DIR

    js = (STATIC_DIR / "flow.js").read_text(encoding="utf-8")
    for label in (
        "✕ Ships anyway",
        "✕ Wrong order",
        "✕ Misses conflict",
        "✋ Held for human",
        "✓ Runs safely",
    ):
        assert label in js, label
    assert 'role: "img"' in js
    assert "aria-label" in js


def test_switches_have_short_history_labels(client: TestClient) -> None:
    shorts = {
        m["id"]: m["switch_short"]
        for s in client.get("/v1/demo/scenarios").json()
        for m in s["mutations"]
    }
    assert shorts["attach-evidence"] == "Customs form"
    assert shorts["non-gdp-carrier"] == "Pharma carrier"
    for short in shorts.values():
        assert short
        assert len(short) <= 18, short


def test_case_highlights_carry_the_technical_fact_as_tooltip(client: TestClient) -> None:
    body = _compare(client, "de-cold-chain-hitl")
    by_kind = {c["kind"]: c for c in body["case_highlights"]}
    assert by_kind["goods"]["technical"] == "carries(sh_1042, pharma_cold)"
    assert by_kind["carrier"]["technical"] == "booked_with(sh_1042, examplecarrier_north)"
    assert by_kind["status"]["technical"] == "certified(examplecarrier_north, gdp)"
    assert "origin_city(sh_1042, hamburg)" in by_kind["route"]["technical"]
    for c in _compare(client, "de-temporal-sla-conflict")["case_highlights"]:
        assert c["technical"].startswith("interval ")
