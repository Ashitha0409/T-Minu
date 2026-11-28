"""FastAPI thin wrapper over `aegis` core package + Mission Control Web UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from aegis.ingest import RESULTS_DIR
from serve.copilot import AUDIT_LOG_PATH, generate_brief, render_deterministic_template_brief
from serve.tools_core import (
    get_store,
    tool_explain_event,
    tool_get_event,
    tool_rank_queue,
    tool_recommend_action,
    tool_recompute_pc,
    ui_archetypes,
    ui_event_replay,
    ui_ops_sim,
    ui_overview,
)

STATIC_HTML = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="AEGIS Collision Risk Decision API", version="0.1.0")


class BriefRequest(BaseModel):
    event_id: str
    cost_ratio: float = 0.05
    what_if_ratio: float = 0.01
    mode: str = "auto"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not STATIC_HTML.exists():
        return HTMLResponse("<h1>AEGIS API Running</h1><p>UI file missing.</p>", status_code=200)
    return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    store = get_store()
    return {"status": "ok", "model_version": store.bundle.model_version}


@app.get("/events/{event_id}")
def get_event_endpoint(event_id: str, reveal_truth: bool = False) -> dict:
    try:
        return tool_get_event(event_id, include_future_truth=reveal_truth)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/events/{event_id}/recommend")
def recommend_endpoint(
    event_id: str,
    cost_ratio: float | None = None,
    lead_time_days: float = 2.0,
) -> dict:
    try:
        return tool_recommend_action(event_id, cost_ratio=cost_ratio, lead_time_days=lead_time_days)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/events/{event_id}/explain")
def explain_endpoint(event_id: str, top_k: int = 6) -> dict:
    try:
        return tool_explain_event(event_id, top_k=top_k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/events/{event_id}/physics")
def physics_endpoint(event_id: str, cdm_index: int = -1) -> dict:
    try:
        return tool_recompute_pc(event_id, cdm_index=cdm_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/queue")
def queue_endpoint(
    budget: int = 20,
    analyst_budget: int = 40,
    cost_ratio: float | None = None,
) -> dict:
    return tool_rank_queue(budget=budget, analyst_budget=analyst_budget, cost_ratio=cost_ratio)


@app.get("/scoreboard")
def scoreboard_endpoint() -> dict:
    path = Path(RESULTS_DIR) / "eval_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Evaluation results not generated yet.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---- Clean Web UI JSON Endpoints ----

@app.get("/api/overview")
def api_overview(
    cost_ratio: float = 0.05,
    use_crc: bool = True,
    use_dilution: bool = True,
    enable_tracking: bool = True,
    manoeuvre_budget: int = 25,
    analyst_budget: int = 50,
    limit: int = 120,
) -> dict:
    return ui_overview(
        cost_ratio=cost_ratio,
        use_crc=use_crc,
        use_dilution=use_dilution,
        enable_tracking=enable_tracking,
        manoeuvre_budget=manoeuvre_budget,
        analyst_budget=analyst_budget,
        limit=limit,
    )


@app.get("/api/events/{event_id}/replay")
def api_event_replay(event_id: str, cost_ratio: float = 0.05) -> dict:
    try:
        return ui_event_replay(event_id, cost_ratio=cost_ratio)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/ops-sim")
def api_ops_sim(cutoff_days: float = 2.0, cost_ratio: float = 0.05) -> dict:
    return ui_ops_sim(cutoff_days=cutoff_days, cost_ratio=cost_ratio)


@app.get("/api/archetypes")
def api_archetypes() -> dict:
    return ui_archetypes()


@app.get("/api/evaluation")
def api_evaluation() -> dict:
    eval_path = Path(RESULTS_DIR) / "eval_results.json"
    ab_path = Path(RESULTS_DIR) / "ablations.json"
    tr_path = Path(RESULTS_DIR) / "train_summary.json"
    return {
        "eval": json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None,
        "ablations": json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.exists() else None,
        "train_summary": json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else None,
    }


@app.post("/api/brief")
def api_brief(req: BriefRequest) -> dict:
    try:
        if req.mode == "deterministic":
            det = render_deterministic_template_brief(
                req.event_id, cost_ratio=req.cost_ratio, what_if_ratio=req.what_if_ratio
            )
            return {"status": "deterministic", **det}
        res = generate_brief(req.event_id, cost_ratio=req.cost_ratio, what_if_ratio=req.what_if_ratio)
        if res["status"] == "api_key_missing":
            det = render_deterministic_template_brief(
                req.event_id, cost_ratio=req.cost_ratio, what_if_ratio=req.what_if_ratio
            )
            return {
                "status": "deterministic_fallback",
                "notice": res["message"],
                "brief": det["brief"],
                "checker": det["checker"],
                "tool_outputs": det["tool_outputs"],
            }
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
