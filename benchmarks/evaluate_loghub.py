"""Real-World Loghub (BGL_2k) Evaluation & Baseline Comparison for TracePulse.

Compares TracePulse's unsupervised IsolationForest against two simple,
interpretable baselines on IBM BlueGene/L (BGL_2k.log) ground-truth labels:
1. Rule Baseline: Flags ERROR / FATAL / SEVERE / FAILURE levels.
2. Template Rarity Baseline: Flags rarest normalized templates via log-frequency.
3. Isolation Forest (TracePulse): Multi-feature ensemble via LogParser + LogAnomalyDetector.

Also measures LLM token-reduction efficiency from SHA-256 anomaly fingerprinting.
Dataset source: https://github.com/logpai/loghub (BGL/BGL_2k.log)
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import LogAnomalyDetector
from src.parser import LogParser
from src.rca_engine import deduplicate_anomalies
from src.sanitizer import compute_token_savings

BGL_URL = "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log"
BGL_PATH = ROOT / "data" / "bgl_2k.log"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"

BGL_LEVEL_MAP = {
    "INFO": "INFO",
    "WARNING": "WARN",
    "SEVERE": "ERROR",
    "ERROR": "ERROR",
    "FATAL": "CRITICAL",
    "FAILURE": "CRITICAL",
}


def ensure_bgl_dataset() -> List[str]:
    """Load cached data/bgl_2k.log, downloading from logpai/loghub if missing."""
    if not BGL_PATH.exists():
        BGL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BGL_URL, BGL_PATH)
    return BGL_PATH.read_text(encoding="utf-8", errors="replace").splitlines()


def parse_bgl_to_tracepulse_df(lines: List[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Adapt BGL_2k.log lines into TracePulse's standard DataFrame schema + ground-truth labels.

    BGL format:
    LABEL TIMESTAMP DATE NODE TIME NODE_REPEAT TYPE COMPONENT LEVEL MESSAGE...
    LABEL == '-' means normal; any other token (e.g., APPREAD, KERNDTLB) means anomaly.
    """
    rows: List[Dict[str, Any]] = []
    y_true: List[int] = []

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 9)
        if len(parts) < 9:
            continue

        label_token = parts[0]
        epoch_sec = float(parts[1])
        component = parts[7]
        raw_level = parts[8].upper()
        message = parts[9] if len(parts) > 9 else ""

        dt = datetime.fromtimestamp(epoch_sec, tz=timezone.utc).replace(tzinfo=None)
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        mapped_level = BGL_LEVEL_MAP.get(raw_level, "INFO")
        # Map BGL severity into HTTP-like status solely so TracePulse's is_error feature
        # works identically without modifying production parser logic.
        status_code = 500 if mapped_level in ("ERROR", "CRITICAL") else 200

        rows.append({
            "raw_line": stripped,
            "line_number": idx,
            "timestamp_str": ts_str,
            "level": mapped_level,
            "service": component,
            "endpoint": "/bgl/event",
            "latency_ms": 0.0,  # BGL has no request-latency field
            "status_code": status_code,
            "message": message,
            "timestamp": dt,
        })
        y_true.append(0 if label_token == "-" else 1)

    df = pd.DataFrame(rows)
    return df, np.asarray(y_true, dtype=int)


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics and AUROC."""
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fpr = fp / max(fp + tn, 1)
    auc = roc_auc_score(y_true, y_score) if len(set(y_true.tolist())) > 1 else 0.0

    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "auroc": round(float(auc), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged": tp + fp,
    }


def run_benchmark() -> Dict[str, Any]:
    lines = ensure_bgl_dataset()
    df_raw, y_true = parse_bgl_to_tracepulse_df(lines)
    total = len(df_raw)
    gt_anomalies = int(y_true.sum())
    gt_rate = round(gt_anomalies / total, 4)

    parser = LogParser()
    df_feat, feature_matrix = parser.engineer_features(df_raw)

    # 1. Baseline A: Simple Rule (ERROR / CRITICAL severity)
    rule_score = df_feat["severity_score"].to_numpy(dtype=float)
    rule_pred = df_feat["level"].isin(["ERROR", "CRITICAL"]).astype(int).to_numpy()
    rule_metrics = eval_predictions(y_true, rule_pred, rule_score)

    # 2. Baseline B: Pure Template Rarity (flag top contamination=0.07 rarest templates)
    rarity_scores = df_feat["template_rarity"].to_numpy(dtype=float)
    rarity_threshold = float(np.quantile(rarity_scores, 0.93))
    rarity_pred = (rarity_scores >= rarity_threshold).astype(int)
    rarity_metrics = eval_predictions(y_true, rarity_pred, rarity_scores)

    # 3. TracePulse: Isolation Forest (evaluated at two contamination settings)
    # 0.07 ~= realistic prior matching BGL; 0.03 = TracePulse default UI setting
    if_results: Dict[str, Dict[str, float]] = {}
    df_if_default = None
    for contam in (0.03, 0.07, 0.10):
        detector = LogAnomalyDetector(contamination=contam, n_estimators=150, random_state=42)
        df_det, det_meta = detector.fit_predict(df_feat, feature_matrix)
        pred = df_det["is_anomaly"].astype(int).to_numpy()
        score = df_det["anomaly_severity"].to_numpy(dtype=float)
        m = eval_predictions(y_true, pred, score)
        m["inference_time_ms"] = det_meta["inference_time_ms"]
        if_results[f"contamination_{contam:.2f}"] = m
        if contam == 0.07:
            df_if_default = df_det

    # 4. Token Savings via SHA-256 Anomaly Fingerprinting on flagged BGL anomalies (c=0.07)
    assert df_if_default is not None
    flagged_df = df_if_default[df_if_default["is_anomaly"]]
    deduped = deduplicate_anomalies(flagged_df)
    payloads = [
        f"[{d.occurrence_count}x | FP:{d.fingerprint[:12]}] {d.normalized_template}\nSample: {d.sample_raw_log}"
        for d in deduped
    ]
    token_stats = compute_token_savings(
        raw_lines=df_raw["raw_line"].tolist(),
        llm_payload_texts=payloads,
    )
    flagged_token_stats = compute_token_savings(
        raw_lines=flagged_df["raw_line"].tolist(),
        llm_payload_texts=payloads,
    )

    # Check overlap: how many unique BGL anomaly patterns are captured vs naive LLM calls
    summary: Dict[str, Any] = {
        "dataset": {
            "name": "logpai/loghub BGL_2k.log",
            "total_logs": total,
            "ground_truth_anomalies": gt_anomalies,
            "anomaly_rate_pct": round(gt_rate * 100, 2),
            "note": "BGL lacks request latency_ms (set to 0.0); evaluation tests level, rolling error rate, and template rarity features.",
        },
        "baselines": {
            "severity_rule_error_critical": rule_metrics,
            "template_rarity_top_7pct": rarity_metrics,
        },
        "isolation_forest": if_results,
        "deduplication_and_tokens": {
            "flagged_anomalies_c07": len(flagged_df),
            "unique_sha256_fingerprints": len(deduped),
            "fingerprint_reduction_pct": round((1 - len(deduped) / max(len(flagged_df), 1)) * 100, 2),
            "vs_all_raw_logs": token_stats,
            "vs_flagged_anomalies_only": flagged_token_stats,
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    res = run_benchmark()
    ds = res["dataset"]
    print("=" * 78)
    print(f"TRACEPULSE REAL-WORLD BENCHMARK: {ds['name']}")
    print(f"Logs: {ds['total_logs']:,} | Ground-Truth Anomalies: {ds['ground_truth_anomalies']} ({ds['anomaly_rate_pct']}%)")
    print("=" * 78)
    print(f"{'Method':<32} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FPR':>6} | {'AUROC':>6} | {'Flagged':>7}")
    print("-" * 78)
    for name, m in [
        ("Rule (ERROR/CRITICAL)", res["baselines"]["severity_rule_error_critical"]),
        ("Template Rarity (top 7%)", res["baselines"]["template_rarity_top_7pct"]),
        ("IsolationForest (c=0.03)", res["isolation_forest"]["contamination_0.03"]),
        ("IsolationForest (c=0.07)", res["isolation_forest"]["contamination_0.07"]),
        ("IsolationForest (c=0.10)", res["isolation_forest"]["contamination_0.10"]),
    ]:
        print(
            f"{name:<32} | {m['precision']:>6.3f} | {m['recall']:>6.3f} | {m['f1']:>6.3f} | "
            f"{m['fpr']:>6.3f} | {m['auroc']:>6.3f} | {m['flagged']:>7}"
        )
    print("-" * 78)
    dt = res["deduplication_and_tokens"]
    print(
        f"Deduplication (c=0.07): {dt['flagged_anomalies_c07']} flagged logs -> "
        f"{dt['unique_sha256_fingerprints']} unique SHA-256 fingerprints "
        f"({dt['fingerprint_reduction_pct']}% fewer LLM calls)"
    )
    print(
        f"Token Reduction vs. All Raw Logs: {dt['vs_all_raw_logs']['raw_tokens']:,} -> "
        f"{dt['vs_all_raw_logs']['sent_tokens']:,} tokens ({dt['vs_all_raw_logs']['savings_pct']}% saved)"
    )
    print(
        f"Token Reduction vs. Flagged Only: {dt['vs_flagged_anomalies_only']['raw_tokens']:,} -> "
        f"{dt['vs_flagged_anomalies_only']['sent_tokens']:,} tokens ({dt['vs_flagged_anomalies_only']['savings_pct']}% saved)"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
