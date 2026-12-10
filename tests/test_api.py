"""FastAPI endpoints (TestClient) and the OpenAI-compatible client against a mock transport."""

from __future__ import annotations

import json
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
