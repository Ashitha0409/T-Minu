"""Integration tests for FastAPI wrapper, MCP tools backend, and 50-event brief-checker pass rate."""

from pathlib import Path

import pytest
from fastapi import HTTPException

from serve.api import (
    api_archetypes,
    api_evaluation,
    api_event_replay,
    api_ops_sim,
    api_overview,
    explain_endpoint,
    get_event_endpoint,
    health,
    index,
    physics_endpoint,
    queue_endpoint,
    recommend_endpoint,
    scoreboard_endpoint,
)
from serve.copilot import render_deterministic_template_brief
from serve.tools_core import (
    tool_explain_event,
    tool_get_event,
    tool_rank_queue,
    tool_recommend_action,
    tool_recompute_pc,
)

ARTIFACTS_READY = (Path("results/aegis_bundle.joblib")).exists()


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model artifacts not generated yet.")
def test_five_mcp_tools_share_grounded_schema():
    ev = tool_get_event("test_0", include_future_truth=False)
    assert ev["event_uid"] == "test_0"
    assert "final_risk" not in ev
    assert all(c["time_to_tca"] >= 2.0 for c in ev["cdm_history"])

    rec = tool_recommend_action("test_0", cost_ratio=0.05, lead_time_days=2.0)
    assert rec["source"] == "aegis.tools_core.recommend_action"
    assert "model_version" in rec
    assert rec["action"] in ("MANOEUVRE", "NO_MANOEUVRE", "ESCALATE", "REQUEST_TRACKING")

    exp = tool_explain_event("test_0")
    assert len(exp["top_classifier_drivers"]) > 0

    phy = tool_recompute_pc("test_0")
    assert "approximation_note" in phy

    q = tool_rank_queue(budget=10)
    assert len(q["top_ranked_events"]) >= 10


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model artifacts not generated yet.")
def test_brief_checker_50_events_100_percent_pass():
    q = tool_rank_queue(budget=40)["top_ranked_events"][:50]
    passed = 0
    for item in q:
        res = render_deterministic_template_brief(item["event_uid"], cost_ratio=0.05)
        if res["checker"]["passed"]:
            passed += 1
    assert passed == len(q), f"Expected 100% pass rate on grounded template briefs, got {passed}/{len(q)}"


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model artifacts not generated yet.")
def test_fastapi_endpoints():
    assert health()["status"] == "ok"

    ev = get_event_endpoint("test_0", reveal_truth=False)
    assert "final_risk" not in ev

    rec = recommend_endpoint("test_0", cost_ratio=0.05)
    assert "calibrated_prob" in rec

    exp = explain_endpoint("test_0", top_k=3)
    assert len(exp["top_classifier_drivers"]) == 3

    phy = physics_endpoint("test_0")
    assert "approximation_note" in phy

    q = queue_endpoint(budget=10, analyst_budget=20, cost_ratio=0.05)
    assert len(q["top_ranked_events"]) >= 10

    sb = scoreboard_endpoint()
    assert "scoreboard_test" in sb

    html_resp = index()
    assert html_resp.status_code == 200
    assert b"AEGIS Mission Control" in html_resp.body

    ov = api_overview(cost_ratio=0.05, limit=10)
    assert ov["total_events"] == 2167
    assert len(ov["queue"]) == 10

    rep = api_event_replay("test_0", cost_ratio=0.05)
    assert len(rep["steps"]) >= 1

    ops = api_ops_sim(cutoff_days=2.0, cost_ratio=0.05)
    assert ops["n_events"] > 0

    arch = api_archetypes()
    assert len(arch["series"]) == 4

    ev_all = api_evaluation()
    assert ev_all["eval"] is not None

    with pytest.raises(HTTPException) as exc_info:
        get_event_endpoint("nonexistent_999999")
    assert exc_info.value.status_code == 404
