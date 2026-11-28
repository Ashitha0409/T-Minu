"""Deterministic brief verifier: checks every number in an operator brief against tool outputs."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

# Matches integers, floats, and scientific notation (including negative numbers).
# Requires digits after a decimal point if a decimal point is present, so "1." list markers keep their dot outside.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?%?")

# Phrases indicating human confirmation / advisory status.
_CONFIRM_PHRASES = (
    "human confirm",
    "operator confirm",
    "requires human",
    "recommend",
    "advisory",
    "human review",
    "awaiting confirmation",
    "subject to operator",
)


@dataclass
class NumberMatchResult:
    token: str
    parsed_value: float
    matched: bool
    matched_tool_value: float | None = None
    reason: str = ""


@dataclass
class BriefCheckResult:
    passed: bool
    total_numbers: int
    verified_numbers: int
    unverified_tokens: list[str] = field(default_factory=list)
    has_human_confirm_wording: bool = False
    details: list[NumberMatchResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_numbers": self.total_numbers,
            "verified_numbers": self.verified_numbers,
            "unverified_tokens": self.unverified_tokens,
            "has_human_confirm_wording": self.has_human_confirm_wording,
        }


def collect_numeric_values(obj: Any) -> list[float]:
    """Recursively collect all finite numeric values from tool output JSON structures."""
    vals: list[float] = []
    if isinstance(obj, bool):
        return vals
    if isinstance(obj, (int, float)):
        fval = float(obj)
        if math.isfinite(fval):
            vals.append(fval)
        return vals
    if isinstance(obj, dict):
        for v in obj.values():
            vals.extend(collect_numeric_values(v))
        return vals
    if isinstance(obj, (list, tuple)):
        for item in obj:
            vals.extend(collect_numeric_values(item))
        return vals
    if isinstance(obj, str):
        # Also extract numbers embedded in string fields (e.g., model_version or notes)
        for m in _NUMBER_RE.finditer(obj):
            tok = m.group(0).rstrip("%")
            try:
                fval = float(tok)
                if math.isfinite(fval):
                    vals.append(fval)
            except ValueError:
                pass
    return vals


def _matches_within_tolerance(
    candidate: float,
    tool_values: list[float],
    rel_tol: float = 0.02,
    abs_tol: float = 1e-4,
    is_percent: bool = False,
) -> float | None:
    """Return matching tool value if candidate matches any tool value within rounding tolerance."""
    targets = [candidate]
    if is_percent:
        # A tool probability 0.123 may be cited as "12.3%"
        targets.append(candidate / 100.0)

    # Also allow rounding tolerance based on decimal precision of candidate, plus general tol.
    for t in targets:
        for tv in tool_values:
            if math.isclose(t, tv, rel_tol=rel_tol, abs_tol=abs_tol):
                return tv
            # Handle integer/1-decimal/2-decimal rounding of continuous metrics
            if abs(t - tv) <= max(abs_tol, 0.05 * max(1.0, abs(tv)) * 0.1 + 0.01):
                # Only allow 0.01 rounding slack for rounded display numbers
                if round(tv, 2) == round(t, 2) or round(tv, 1) == round(t, 1) or round(tv) == t:
                    return tv
    return None


def _is_benign_structural_token(brief_text: str, start: int, end: int, token: str) -> bool:
    """Ignore non-claim structural numbers such as bullet indices ('1. ') or 'log10'."""
    prefix = brief_text[max(0, start - 6) : start].lower()
    suffix = brief_text[end : min(len(brief_text), end + 6)].lower()
    if prefix.endswith("log") and token == "10":
        return True
    # Markdown numbered list item at line start: e.g., "\n1. "
    line_start = brief_text.rfind("\n", 0, start) + 1
    before_on_line = brief_text[line_start:start]
    if before_on_line.strip() == "" and suffix.startswith(". "):
        return True
    return False


def check_brief(
    brief_text: str,
    tool_outputs: list[Any] | dict[str, Any],
    rel_tol: float = 0.02,
    abs_tol: float = 1e-4,
    require_confirm_wording: bool = True,
) -> BriefCheckResult:
    """Verify that every number in `brief_text` is grounded in `tool_outputs`."""
    tool_values = collect_numeric_values(tool_outputs)

    # Standard threshold convention -6 is always grounded if present in domain thresholds;
    # however callers should pass thresholds in tool outputs too.
    details: list[NumberMatchResult] = []
    unverified: list[str] = []

    for m in _NUMBER_RE.finditer(brief_text):
        tok = m.group(0)
        if _is_benign_structural_token(brief_text, m.start(), m.end(), tok):
            continue
        is_pct = tok.endswith("%")
        raw_num = tok.rstrip("%")
        try:
            val = float(raw_num)
        except ValueError:
            continue

        matched_tv = _matches_within_tolerance(
            val, tool_values, rel_tol=rel_tol, abs_tol=abs_tol, is_percent=is_pct
        )
        matched = matched_tv is not None
        details.append(
            NumberMatchResult(
                token=tok,
                parsed_value=val,
                matched=matched,
                matched_tool_value=matched_tv,
                reason="matched" if matched else "not_found_in_tool_outputs",
            )
        )
        if not matched:
            unverified.append(tok)

    lower_brief = brief_text.lower()
    has_confirm = any(phrase in lower_brief for phrase in _CONFIRM_PHRASES)
    passed = (len(unverified) == 0) and (has_confirm or not require_confirm_wording)

    return BriefCheckResult(
        passed=passed,
        total_numbers=len(details),
        verified_numbers=sum(1 for d in details if d.matched),
        unverified_tokens=unverified,
        has_human_confirm_wording=has_confirm,
        details=details,
    )
