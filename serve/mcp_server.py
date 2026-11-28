"""Section 9: Official MCP server over stdio exposing only the 5 read-only AEGIS tools."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from serve.tools_core import (
    tool_explain_event,
    tool_get_event,
    tool_rank_queue,
    tool_recommend_action,
    tool_recompute_pc,
)

mcp = FastMCP("aegis-conjunction-triage")


@mcp.tool()
def get_event(event_id: str) -> dict:
    """Return metadata and pre-cutoff CDM history (time_to_tca, risk, miss_distance, sigmas)."""
    return tool_get_event(event_id, include_future_truth=False)


@mcp.tool()
def recommend_action(
    event_id: str,
    cost_ratio: float = 0.05,
    lead_time_days: float = 2.0,
) -> dict:
    """Return calibrated probability, forecast final risk, conformal interval, and decision."""
    return tool_recommend_action(event_id, cost_ratio=cost_ratio, lead_time_days=lead_time_days)


@mcp.tool()
def explain_event(event_id: str) -> dict:
    """Return top SHAP feature attributions in plain operational names."""
    return tool_explain_event(event_id)


@mcp.tool()
def recompute_pc(event_id: str, cdm_index: int = -1) -> dict:
    """Recompute 2D Gaussian Pc and encounter-plane ellipses (labeled approximate)."""
    return tool_recompute_pc(event_id, cdm_index=cdm_index)


@mcp.tool()
def rank_queue(budget: int = 20) -> dict:
    """Return fleet events ranked by expected loss avoided per unit cost under a budget."""
    return tool_rank_queue(budget=budget)


if __name__ == "__main__":
    mcp.run(transport="stdio")
