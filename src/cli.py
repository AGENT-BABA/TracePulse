"""Pipe-friendly Command-Line Interface (CLI) for TracePulse.

Examples:
    python -m src.cli data/sample_logs.log
    python -m src.cli data/sample_logs.log --format json --contamination 0.05
    Get-Content app.log | python -m src.cli - --format text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.detector import LogAnomalyDetector
from src.parser import LogParser
from src.rca_engine import IncidentGrouper, RCAEngine, summarize_llm_efficiency


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracepulse",
        description="Hybrid ML (Isolation Forest) & LLM Log Anomaly Root-Cause Analyzer CLI",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="Path to log file, or '-' to read from stdin (default: stdin).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.03,
        help="Expected anomaly proportion for IsolationForest (default: 0.03).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=150,
        help="Number of trees in IsolationForest (default: 150).",
    )
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=60,
        help="Temporal gap (seconds) for clustering anomalies per service (default: 60).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format: human-readable text or structured JSON (default: text).",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Use configured OpenAI-compatible LLM endpoint (defaults to offline heuristic mode).",
    )
    parser.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable local PII/secret redaction before constructing LLM payloads.",
    )
    parser.add_argument(
        "--redact-ips",
        action="store_true",
        help="Also redact IPv4 addresses during local secret scrubbing.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional file path to write output instead of stdout.",
    )
    return parser


def _read_lines(source: str) -> List[str]:
    if source == "-":
        return sys.stdin.read().splitlines()
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def run_pipeline(
    lines: List[str],
    contamination: float = 0.03,
    n_estimators: int = 150,
    window_seconds: int = 60,
    use_llm: bool = False,
    redact_pii: bool = True,
    redact_ips: bool = False,
) -> Dict[str, Any]:
    """Execute end-to-end TracePulse pipeline and return structured results."""
    parser = LogParser()
    df_parsed = parser.parse_lines(lines)
    if df_parsed.empty:
        return {
            "metrics": {
                "total_logs": 0,
                "anomalies_detected": 0,
                "normal_logs": 0,
                "anomaly_rate_pct": 0.0,
                "inference_time_ms": 0.0,
                "grouped_incidents": 0,
            },
            "efficiency": {
                "unique_fingerprints": 0,
                "llm_calls_saved": 0,
                "raw_tokens": 0,
                "sent_tokens": 0,
                "tokens_saved": 0,
                "savings_pct": 0.0,
                "estimated_savings_usd": 0.0,
                "pii_redactions": 0,
            },
            "incidents": [],
        }

    df_featured, feature_matrix = parser.engineer_features(df_parsed)
    detector = LogAnomalyDetector(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=42,
    )
    df_results, metrics = detector.fit_predict(df_featured, feature_matrix)

    anomalies_df = df_results[df_results["is_anomaly"]].copy()
    incidents = IncidentGrouper.group_anomalies(anomalies_df, window_seconds=window_seconds)

    rca_engine = RCAEngine(redact_pii=redact_pii, redact_ips=redact_ips)
    reports = rca_engine.analyze_all_incidents(incidents, force_heuristic=not use_llm)
    efficiency = summarize_llm_efficiency(
        raw_lines=df_results["raw_line"].tolist(),
        incidents=incidents,
        reports=reports,
    )

    metrics["grouped_incidents"] = len(incidents)
    return {
        "metrics": metrics,
        "efficiency": efficiency,
        "incidents": [
            {
                **rep.model_dump(),
                "service": inc.service,
                "start_time": inc.start_time.isoformat(),
                "end_time": inc.end_time.isoformat(),
                "duration_sec": round(inc.duration_seconds(), 2),
                "avg_latency_ms": inc.avg_latency,
                "max_latency_ms": inc.max_latency,
            }
            for inc, rep in zip(incidents, reports)
        ],
    }


def format_text_report(result: Dict[str, Any]) -> str:
    """Format pipeline result dictionary into concise terminal output."""
    m = result["metrics"]
    e = result["efficiency"]
    lines = [
        "=" * 70,
        "TRACEPULSE LOG ANOMALY & RCA SUMMARY",
        "=" * 70,
        f"Logs Parsed:         {m['total_logs']:,}",
        f"Anomalies Flagged:   {m['anomalies_detected']:,} ({m['anomaly_rate_pct']}%)",
        f"Grouped Incidents:   {m['grouped_incidents']} (Unique Fingerprints: {e['unique_fingerprints']})",
        f"ML Inference Time:   {m['inference_time_ms']} ms",
        f"LLM Calls Saved:     {e['llm_calls_saved']:,} (via SHA-256 deduplication)",
        f"Est. Token Savings:  {e['savings_pct']}% ({e['raw_tokens']:,} -> {e['sent_tokens']:,} tokens)",
        f"PII/Secrets Scrubbed:{e['pii_redactions']}",
        "-" * 70,
    ]

    if not result["incidents"]:
        lines.append("No incident clusters detected.")
    else:
        for inc in result["incidents"]:
            fp_short = inc["fingerprint"][:12] if inc.get("fingerprint") else "n/a"
            lines.extend([
                f"[{inc['severity']}] {inc['incident_id']} | {inc['service']} | {inc['incident_title']}",
                f"  Occurrences: {inc['occurrence_count']}x | FP: {fp_short} | Max Latency: {inc['max_latency_ms']}ms | Duration: {inc['duration_sec']}s",
                f"  Root Cause:  {inc['root_cause']}",
                "  Remediations:",
                *[f"    {idx}. {step}" for idx, step in enumerate(inc["remediation_steps"], 1)],
                "",
            ])

    lines.append("=" * 70)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        raw_lines = _read_lines(args.input)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    result = run_pipeline(
        lines=raw_lines,
        contamination=args.contamination,
        n_estimators=args.n_estimators,
        window_seconds=args.window_seconds,
        use_llm=args.llm,
        redact_pii=not args.no_redact,
        redact_ips=args.redact_ips,
    )

    output = (
        json.dumps(result, indent=2)
        if args.output_format == "json"
        else format_text_report(result)
    )

    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
