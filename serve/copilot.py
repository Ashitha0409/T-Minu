"""Section 8: AI Operator Copilot calling MCP tools + logging + Brief Checker verification."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aegis.ingest import RESULTS_DIR
from serve.brief_checker import check_brief
from serve.tools_core import (
    tool_explain_event,
    tool_get_event,
    tool_rank_queue,
    tool_recommend_action,
    tool_recompute_pc,
)

AUDIT_LOG_PATH = RESULTS_DIR / "brief_audit_log.jsonl"

SYSTEM_PROMPT = """You are AEGIS Operator Copilot, a decision-support brief writer for spacecraft conjunction triage.
HARD RULES:
1. Never state ANY number that did not come directly from a tool output in this session.
2. You recommend only; a human operator must confirm before any manoeuvre or dismissal. State this explicitly.
3. Structure the brief with:
   - Recommendation & Confidence (action, calibrated probability, forecast final risk, conformal interval)
   - Top Drivers (from explain_event SHAP attributions)
   - Cost Sensitivity / What-If (comparing two cost ratios from recommend_action)
   - Physics Cross-Check (from recompute_pc, noting the shared-RTN approximation)
   - Audit Trail (list the tool names called and model_version).
Keep the brief concise, factual, and free of any ungrounded numbers."""


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_event":
        return tool_get_event(args["event_id"], include_future_truth=False)
    if name == "recommend_action":
        return tool_recommend_action(
            args["event_id"],
            cost_ratio=args.get("cost_ratio"),
            lead_time_days=args.get("lead_time_days", 2.0),
        )
    if name == "explain_event":
        return tool_explain_event(args["event_id"])
    if name == "recompute_pc":
        return tool_recompute_pc(args["event_id"], cdm_index=args.get("cdm_index", -1))
    if name == "rank_queue":
        return tool_rank_queue(budget=args.get("budget", 20))
    raise ValueError(f"Unknown tool: {name}")


ANTHROPIC_TOOLS = [
    {
        "name": "get_event",
        "description": "Fetch event metadata and pre-cutoff CDM history.",
        "input_schema": {
            "type": "object",
            "properties": {"event_id": {"type": "string"}},
            "required": ["event_id"],
        },
    },
    {
        "name": "recommend_action",
        "description": "Compute action, calibrated probability, forecast risk, conformal interval.",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_id": {"type": "string"},
                "cost_ratio": {"type": "number"},
                "lead_time_days": {"type": "number"},
            },
            "required": ["event_id"],
        },
    },
    {
        "name": "explain_event",
        "description": "Return top SHAP feature attributions in plain English.",
        "input_schema": {
            "type": "object",
            "properties": {"event_id": {"type": "string"}},
            "required": ["event_id"],
        },
    },
    {
        "name": "recompute_pc",
        "description": "Recompute approximate 2D Gaussian physics Pc and encounter-plane ellipses.",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_id": {"type": "string"},
                "cdm_index": {"type": "integer"},
            },
            "required": ["event_id"],
        },
    },
    {
        "name": "rank_queue",
        "description": "Rank fleet alerts under a manoeuvre slot budget.",
        "input_schema": {
            "type": "object",
            "properties": {"budget": {"type": "integer"}},
        },
    },
]


def _append_audit_log(entry: dict[str, Any], log_path: Path = AUDIT_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def generate_brief(
    event_id: str | int,
    cost_ratio: float = 0.05,
    what_if_ratio: float = 0.01,
    log_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """Generate an operator brief via Anthropic tool-use if ANTHROPIC_API_KEY is set.

    Never fabricates an LLM response if no API key is configured; instead returns real tool
    outputs and a clear configuration status alongside deterministic brief_checker validation.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # Gather real tool outputs deterministically so the UI can inspect raw grounded data
        t_ev = tool_get_event(event_id, include_future_truth=False)
        t_rec = tool_recommend_action(event_id, cost_ratio=cost_ratio)
        t_wi = tool_recommend_action(event_id, cost_ratio=what_if_ratio)
        t_exp = tool_explain_event(event_id)
        t_phy = tool_recompute_pc(event_id)
        return {
            "status": "api_key_missing",
            "message": "Set ANTHROPIC_API_KEY to invoke live LLM brief generation. Real tool outputs returned.",
            "brief": None,
            "checker": None,
            "tool_calls": ["get_event", "recommend_action", "recommend_action(what_if)", "explain_event", "recompute_pc"],
            "tool_outputs": [t_ev, t_rec, t_wi, t_exp, t_phy],
        }

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    model_name = os.environ.get("AEGIS_COPILOT_MODEL", "claude-sonnet-4-20250514")
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Write an operator conjunction brief for event '{event_id}' at cost_ratio={cost_ratio}. "
                f"Also check what-if sensitivity at cost_ratio={what_if_ratio}, inspect SHAP drivers, "
                "and cross-check physics Pc."
            ),
        }
    ]
    called_tools: list[dict[str, Any]] = []
    tool_outputs: list[Any] = []
    final_text = ""

    for _ in range(8):
        resp = client.messages.create(
            model=model_name,
            max_tokens=900,
            system=SYSTEM_PROMPT,
            tools=ANTHROPIC_TOOLS,
            messages=messages,
        )
        assistant_blocks = []
        tool_results_blocks = []
        for block in resp.content:
            if block.type == "text":
                final_text += block.text
                assistant_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                assistant_blocks.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
                res = _dispatch_tool(block.name, block.input)
                called_tools.append({"name": block.name, "input": block.input})
                tool_outputs.append(res)
                tool_results_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(res),
                })

        messages.append({"role": "assistant", "content": assistant_blocks})
        if resp.stop_reason != "tool_use":
            break
        messages.append({"role": "user", "content": tool_results_blocks})

    checker = check_brief(final_text, tool_outputs).to_dict()
    audit_entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event_id": str(event_id),
        "llm_model": model_name,
        "tool_calls": called_tools,
        "tool_outputs": tool_outputs,
        "brief": final_text,
        "checker": checker,
    }
    _append_audit_log(audit_entry, log_path=log_path)

    return {
        "status": "ok",
        "brief": final_text,
        "checker": checker,
        "tool_calls": called_tools,
        "tool_outputs": tool_outputs,
        "audit_log": str(log_path),
    }


def render_deterministic_template_brief(event_id: str | int, cost_ratio: float = 0.05, what_if_ratio: float = 0.01) -> dict[str, Any]:
    """Deterministic template brief strictly formatted from tool outputs (for offline brief-checker testing)."""
    t_ev = tool_get_event(event_id, include_future_truth=False)
    t_rec = tool_recommend_action(event_id, cost_ratio=cost_ratio)
    t_wi = tool_recommend_action(event_id, cost_ratio=what_if_ratio)
    t_exp = tool_explain_event(event_id, top_k=3)
    t_phy = tool_recompute_pc(event_id)
    tool_outputs = [t_ev, t_rec, t_wi, t_exp, t_phy]

    drivers = t_exp.get("top_classifier_drivers", [])
    driver_lines = "; ".join(
        f"{d['plain_name']} (val={d['feature_value']}, SHAP={d['shap_value']})"
        for d in drivers
    )
    ci = t_rec["conformal_interval"]
    latest = t_ev["cdm_history"][-1]
    brief = (
        f"Event {t_ev['event_uid']} (Mission {t_ev['mission_id']}, {t_ev['c_object_type']}): "
        f"Recommendation = {t_rec['action']} (confidence: {t_rec['confidence']}; "
        f"optimal-stopping step: {t_rec['optimal_stopping_action']}). "
        f"Human operator confirms before execution.\n"
        f"Calibrated probability = {t_rec['calibrated_prob']}, forecast final risk = {t_rec['forecast_final_risk']} "
        f"(interval [{ci[0]}, {ci[1]}] at coverage {t_rec['coverage_level']}). "
        f"Latest visible CDM at {latest['time_to_tca']} days to TCA reported risk {latest['risk']} "
        f"and miss distance {latest['miss_distance_m']} m.\n"
        f"Top drivers: {driver_lines}.\n"
        f"What-if cost_ratio={t_wi['cost_ratio']} -> {t_wi['action']}.\n"
        f"Physics cross-check (approximate shared-RTN): log10 Pc = {t_phy.get('physics_log10_pc')}, "
        f"hard-body radius = {t_phy.get('hard_body_radius_m')} m.\n"
        f"Tools: get_event, recommend_action, explain_event, recompute_pc ({t_rec['model_version']})."
    )
    chk = check_brief(brief, tool_outputs).to_dict()
    return {"brief": brief, "checker": chk, "tool_outputs": tool_outputs}
