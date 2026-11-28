"""Unit tests for the deterministic brief checker."""

from serve.brief_checker import check_brief


def test_brief_checker_passes_grounded_brief():
    tool_outputs = [
        {
            "source": "get_event",
            "model_version": "aegis-v1",
            "event_id": 42,
            "n_cdms": 8,
            "latest_risk": -5.42,
            "time_to_tca": 2.35,
        },
        {
            "source": "recommend_action",
            "model_version": "aegis-v1",
            "action": "ESCALATE",
            "calibrated_prob": 0.184,
            "forecast_final_risk": -5.81,
            "conformal_interval": [-6.45, -5.12],
            "coverage_level": 0.90,
            "cost_ratio": 0.05,
        },
    ]
    brief = (
        "Recommendation for Event 42: ESCALATE for human confirmation.\n"
        "1. Latest observed risk is -5.42 (log10 Pc) at 2.35 days to TCA across 8 CDMs.\n"
        "2. Calibrated probability is 18.4% with forecast final risk -5.81 "
        "(90% interval [-6.45, -5.12]) at cost ratio 0.05.\n"
        "This is an advisory recommendation; operator confirms before execution."
    )
    res = check_brief(brief, tool_outputs)
    assert res.passed, f"Expected pass, unverified={res.unverified_tokens}"
    assert res.has_human_confirm_wording


def test_brief_checker_catches_hallucinated_number():
    tool_outputs = [{"event_id": 42, "calibrated_prob": 0.184}]
    brief = (
        "Recommendation for Event 42: MANOEUVRE (requires human confirmation). "
        "Calibrated probability is 18.4% and fuel cost is 99.9 kg."
    )
    res = check_brief(brief, tool_outputs)
    assert not res.passed
    assert "99.9" in res.unverified_tokens


def test_brief_checker_requires_human_confirm_wording():
    tool_outputs = [{"event_id": 42, "calibrated_prob": 0.184}]
    brief = "Event 42 probability is 18.4%. Execute burn immediately."
    res = check_brief(brief, tool_outputs)
    assert not res.passed
    assert not res.has_human_confirm_wording
