"""Local PII/Secret Redaction and LLM Token-Savings Utilities for TracePulse.

Scrubs sensitive credentials, tokens, and personal identifiers locally before
any log payload is sent to an external LLM endpoint, and estimates token/cost
reduction achieved via deduplication and SHA-256 fingerprinting.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Pattern, Sequence, Tuple

# Ordered from most specific (JWT / API keys / headers) to more general patterns
_REDACTION_RULES: Tuple[Tuple[Pattern[str], str], ...] = (
    # Authorization Bearer tokens
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1<REDACTED_TOKEN>"),
    # JWTs (three base64url segments starting with eyJ)
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "<REDACTED_JWT>"),
    # Common provider API keys (OpenAI/Anthropic sk-, GitHub ghp_/gho_/github_pat_, Slack xox, AWS AKIA, Google AIza)
    (
        re.compile(
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
            r"github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
            r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b"
        ),
        "<REDACTED_KEY>",
    ),
    # Key-value secret assignments (JSON or plain-text logs)
    (
        re.compile(
            r"(?i)((?:password|passwd|pwd|secret|client_secret|api_key|apikey|access_token|"
            r"refresh_token|auth_token|private_key)\s*[\"']?\s*[:=]\s*[\"']?)"
            r"([^\"'\s,;}\]]+)"
        ),
        r"\1<REDACTED>",
    ),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<REDACTED_EMAIL>"),
    # US SSN pattern
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "<REDACTED_SSN>"),
    # Payment card-like 13-19 digit sequences (bounded single separator avoids ReDoS)
    (re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), "<REDACTED_CARD>"),
)

_IP_RULE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


class SecretRedactor:
    """Deterministic local redactor for PII and secret material in log payloads."""

    def __init__(self, redact_ips: bool = False) -> None:
        self.redact_ips = redact_ips

    def redact(self, text: str) -> Tuple[str, int]:
        """Redact sensitive values from text and return (sanitized_text, replacement_count)."""
        if not text:
            return text, 0

        sanitized = text
        total_replacements = 0

        for pattern, replacement in _REDACTION_RULES:
            sanitized, count = pattern.subn(replacement, sanitized)
            total_replacements += count

        if self.redact_ips:
            sanitized, count = _IP_RULE.subn("<REDACTED_IP>", sanitized)
            total_replacements += count

        return sanitized, total_replacements

    def redact_many(self, texts: Sequence[str]) -> Tuple[List[str], int]:
        """Redact a sequence of strings and aggregate total replacements."""
        out: List[str] = []
        total = 0
        for t in texts:
            clean, count = self.redact(t)
            out.append(clean)
            total += count
        return out, total


def estimate_tokens(text: str) -> int:
    """Approximate LLM token count (~4 characters per token heuristic).

    Avoids bundling a heavy tokenizer dependency while giving consistent,
    repeatable relative savings comparisons across pipelines.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def compute_token_savings(
    raw_lines: Sequence[str],
    llm_payload_texts: Sequence[str],
    input_cost_per_1m_usd: float = 0.15,
) -> Dict[str, float | int]:
    """Compare naive raw-log LLM input cost vs. deduplicated fingerprint payload cost.

    Default price ($0.15 / 1M input tokens) reflects typical lightweight models
    such as gpt-4o-mini.
    """
    raw_tokens = sum(estimate_tokens(line) for line in raw_lines)
    sent_tokens = sum(estimate_tokens(payload) for payload in llm_payload_texts)
    tokens_saved = max(0, raw_tokens - sent_tokens)
    savings_pct = round((tokens_saved / raw_tokens) * 100, 2) if raw_tokens > 0 else 0.0

    cost_raw = (raw_tokens / 1_000_000) * input_cost_per_1m_usd
    cost_sent = (sent_tokens / 1_000_000) * input_cost_per_1m_usd

    return {
        "raw_tokens": raw_tokens,
        "sent_tokens": sent_tokens,
        "tokens_saved": tokens_saved,
        "savings_pct": savings_pct,
        "estimated_raw_cost_usd": round(cost_raw, 6),
        "estimated_sent_cost_usd": round(cost_sent, 6),
        "estimated_savings_usd": round(max(0.0, cost_raw - cost_sent), 6),
        "input_cost_per_1m_usd": input_cost_per_1m_usd,
    }
