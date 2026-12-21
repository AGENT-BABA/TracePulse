"""Log Parser and Feature Engineering Pipeline for TracePulse.

Extracts structured telemetry from raw log streams (JSON lines with regex
fallback and multi-line traceback grouping) and engineers statistical,
temporal, and message-rarity features for unsupervised anomaly detection.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Regex pattern to parse structured pipe-delimited logs:
# YYYY-MM-DD HH:MM:SS,mmm | LEVEL | SERVICE | ENDPOINT | LATENCY_MS | STATUS_CODE | MESSAGE
LOG_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\s*\|\s*"
    r"(?P<level>[A-Za-z]+)\s*\|\s*"
    r"(?P<service>[A-Za-z0-9_.-]+)\s*\|\s*"
    r"(?P<endpoint>[/\w.-]+)\s*\|\s*"
    r"(?P<latency_ms>[\d.]+)\s*\|\s*"
    r"(?P<status_code>\d{3})\s*\|\s*"
    r"(?P<message>.*)$"
)

SEVERITY_MAP: Dict[str, int] = {
    "DEBUG": 0,
    "INFO": 1,
    "WARN": 2,
    "WARNING": 2,
    "ERROR": 4,
    "CRITICAL": 5,
    "FATAL": 5,
}

FEATURE_COLUMNS = [
    "latency_ms",
    "is_error",
    "severity_score",
    "rolling_error_rate",
    "rolling_latency_mean",
    "latency_zscore",
    "template_rarity",
]

PARSED_COLUMNS = [
    "raw_line",
    "line_number",
    "timestamp_str",
    "level",
    "service",
    "endpoint",
    "latency_ms",
    "status_code",
    "message",
    "timestamp",
]

# Precompiled regexes for high-performance message template normalization
RE_TS = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
    r"|\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
)
RE_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
RE_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
RE_ENTITY = re.compile(r"\b(cart|user|txn|order|vault|intent|sku|sku-|res)_[0-9a-zA-Z]+\b", re.IGNORECASE)
RE_NUM = re.compile(r"\b\d+(?:\.\d+)?(?=(?:ms|us|ns|s|kb|mb|gb)?\b)")
RE_WS = re.compile(r"\s+")

# Multi-line traceback & stack trace continuation helpers
RE_JAVA_FRAME = re.compile(r"^(?:at\s+[\w.$<>]+\(.*\)|\.{3}\s+\d+\s+more)$")
RE_EXCEPTION_LINE = re.compile(
    r"^[A-Za-z_][\w.]*(?:Error|Exception|Throwable|Failure|Panic|Interrupt)\b(?::.*)?$"
)
TRACEBACK_HEADER = "Traceback (most recent call last):"
TRACEBACK_CHAIN_PREFIXES = (
    "Caused by:",
    "Suppressed:",
    "During handling of the above exception",
    "The above exception was the direct cause",
)


def _format_ts(dt: datetime) -> str:
    """Format naive datetime into YYYY-MM-DD HH:MM:SS,mmm."""
    return dt.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]


def _normalize_json_timestamp(val: Any, fallback_ts_str: Optional[str]) -> str:
    """Normalize ISO-8601, epoch, or custom timestamp values into YYYY-MM-DD HH:MM:SS,mmm."""
    if val is None or val == "":
        return fallback_ts_str or _format_ts(datetime.now(timezone.utc).replace(tzinfo=None))

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        epoch = float(val)
        if epoch > 1e12:
            epoch /= 1000.0
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc).replace(tzinfo=None)
        return _format_ts(dt)

    ts_text = str(val).strip()
    # Handle standard log format directly
    if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}$", ts_text):
        return ts_text

    try:
        iso_text = ts_text.replace("Z", "+00:00").replace(",", ".")
        dt = datetime.fromisoformat(iso_text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return _format_ts(dt)
    except ValueError:
        parsed = pd.to_datetime(ts_text, errors="coerce")
        if not pd.isna(parsed):
            dt = parsed.to_pydatetime()
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return _format_ts(dt)

    return fallback_ts_str or _format_ts(datetime.now(timezone.utc).replace(tzinfo=None))


def _parse_json_record(
    line_str: str,
    line_num: int,
    fallback_ts_str: Optional[str],
) -> Optional[List[Any]]:
    """Attempt to parse a single line as structured JSON log telemetry."""
    try:
        obj = json.loads(line_str)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    if not isinstance(obj, dict):
        return None

    ts_val = (
        obj.get("timestamp")
        if "timestamp" in obj
        else obj.get("ts")
        or obj.get("time")
        or obj.get("@timestamp")
        or obj.get("datetime")
        or obj.get("created_at")
    )
    timestamp_str = _normalize_json_timestamp(ts_val, fallback_ts_str)

    raw_level = (
        obj.get("level")
        or obj.get("severity")
        or obj.get("levelname")
        or obj.get("log_level")
        or obj.get("lvl")
        or "INFO"
    )
    level = str(raw_level).upper()

    service = str(
        obj.get("service")
        or obj.get("service_name")
        or obj.get("app")
        or obj.get("application")
        or obj.get("logger")
        or obj.get("component")
        or "unknown-service"
    )

    endpoint = str(
        obj.get("endpoint")
        or obj.get("path")
        or obj.get("url")
        or obj.get("uri")
        or obj.get("route")
        or "/"
    )

    raw_latency = (
        obj.get("latency_ms")
        if "latency_ms" in obj
        else obj.get("latency")
        if "latency" in obj
        else obj.get("duration_ms")
        if "duration_ms" in obj
        else obj.get("duration")
        if "duration" in obj
        else obj.get("response_time_ms")
        if "response_time_ms" in obj
        else obj.get("elapsed_ms", 0.0)
    )
    try:
        latency = float(raw_latency) if raw_latency is not None else 0.0
    except (ValueError, TypeError):
        latency = 0.0

    raw_msg = (
        obj.get("message")
        if "message" in obj
        else obj.get("msg")
        if "msg" in obj
        else obj.get("log")
        if "log" in obj
        else obj.get("event")
        if "event" in obj
        else obj.get("detail", "")
    )
    if raw_msg is None:
        message = ""
    elif isinstance(raw_msg, str):
        message = raw_msg
    else:
        message = json.dumps(raw_msg, default=str)

    err_val = obj.get("error") or obj.get("err") or obj.get("exception")
    stack_val = (
        obj.get("stack")
        or obj.get("stack_trace")
        or obj.get("stacktrace")
        or obj.get("traceback")
        or obj.get("exc_info")
    )

    has_error_detail = False
    if isinstance(err_val, dict):
        has_error_detail = True
        err_msg = err_val.get("message") or err_val.get("msg") or err_val.get("type") or ""
        err_stack = err_val.get("stack") or err_val.get("stacktrace") or err_val.get("traceback") or ""
        if err_msg and str(err_msg) not in message:
            message = f"{message} | {err_msg}" if message else str(err_msg)
        if err_stack and str(err_stack) not in message:
            message = f"{message}\n{err_stack}" if message else str(err_stack)
    elif err_val:
        has_error_detail = True
        err_str = str(err_val)
        if err_str not in message:
            message = f"{message} | {err_str}" if message else err_str

    if stack_val:
        has_error_detail = True
        stack_str = str(stack_val)
        if stack_str not in message:
            message = f"{message}\n{stack_str}" if message else stack_str

    raw_status = (
        obj.get("status_code")
        if "status_code" in obj
        else obj.get("status")
        if "status" in obj
        else obj.get("http_status")
        if "http_status" in obj
        else obj.get("code")
    )
    try:
        if raw_status is not None and str(raw_status).strip() != "":
            status = int(raw_status)
        else:
            status = 500 if (level in ("ERROR", "CRITICAL", "FATAL") or has_error_detail) else 200
    except (ValueError, TypeError):
        status = 500 if (level in ("ERROR", "CRITICAL", "FATAL") or has_error_detail) else 200

    return [
        line_str,
        line_num,
        timestamp_str,
        level,
        service,
        endpoint,
        latency,
        status,
        message,
    ]


class LogParser:
    """Parses raw text/JSON logs and creates normalized analytical features for ML anomaly detection."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()

    @staticmethod
    def normalize_message_template(message: str) -> str:
        """Normalize dynamic identifiers into template tokens for rarity and deduplication."""
        if not message:
            return "<EMPTY>"
        t = RE_TS.sub("<TS>", message)
        t = RE_UUID.sub("<UUID>", t)
        t = RE_IP.sub("<IP>", t)
        t = RE_HEX.sub("<HEX>", t)
        t = RE_ENTITY.sub(r"<\1_ID>", t)
        t = RE_NUM.sub("<NUM>", t)
        t = RE_WS.sub(" ", t).strip()
        return t

    def parse_lines(self, lines: List[str]) -> pd.DataFrame:
        """Parse raw JSON or pipe-delimited log lines with multi-line traceback grouping.

        Attempts structured JSON parsing first before falling back to regex patterns.
        Groups Python Tracebacks, indented stack frames, and exception chains onto
        their parent log entry so they are not scored as independent anomalies.
        """
        rows: List[List[Any]] = []
        in_traceback = False
        last_ts_str: Optional[str] = None

        for line_num, raw_line in enumerate(lines, start=1):
            raw_no_nl = raw_line.rstrip("\r\n")
            line_str = raw_no_nl.strip()

            if not line_str:
                in_traceback = False
                continue

            if line_str.startswith("#") and not in_traceback:
                continue

            # 1. Structured JSON parsing (fast-path check for JSON object)
            if line_str[0] == "{":
                json_row = _parse_json_record(line_str, line_num, last_ts_str)
                if json_row is not None:
                    last_ts_str = json_row[2]
                    rows.append(json_row)
                    in_traceback = TRACEBACK_HEADER in json_row[8]
                    continue

            # 2. Fallback to standard pipe-delimited regex log format
            match = LOG_PATTERN.match(line_str)
            if match:
                g = match.groups()
                try:
                    latency = float(g[4])
                    status = int(g[5])
                except (ValueError, TypeError):
                    in_traceback = False
                    continue

                last_ts_str = g[0]
                rows.append([
                    line_str,
                    line_num,
                    g[0],
                    g[1].upper(),
                    g[2],
                    g[3],
                    latency,
                    status,
                    g[6],
                ])
                in_traceback = TRACEBACK_HEADER in g[6]
                continue

            # 3. Multi-line traceback / stack trace continuation grouping
            if rows:
                is_indented = raw_no_nl[0] in (" ", "\t")
                is_tb_header = line_str.startswith(TRACEBACK_HEADER)
                is_chain_line = line_str.startswith(TRACEBACK_CHAIN_PREFIXES)
                is_java_frame = bool(RE_JAVA_FRAME.match(line_str))
                is_exc_line = bool(RE_EXCEPTION_LINE.match(line_str))

                if is_tb_header or is_chain_line:
                    rows[-1][0] += "\n" + raw_no_nl
                    rows[-1][8] += "\n" + raw_no_nl
                    in_traceback = True
                    continue

                if is_indented or is_java_frame:
                    rows[-1][0] += "\n" + raw_no_nl
                    rows[-1][8] += "\n" + raw_no_nl
                    in_traceback = True
                    continue

                if in_traceback:
                    rows[-1][0] += "\n" + raw_no_nl
                    rows[-1][8] += "\n" + raw_no_nl
                    # Final unindented exception line ends Python traceback block
                    if is_exc_line or ":" in line_str:
                        in_traceback = False
                    continue

                if is_exc_line and rows[-1][3] in ("ERROR", "CRITICAL", "FATAL", "WARN", "WARNING"):
                    rows[-1][0] += "\n" + raw_no_nl
                    rows[-1][8] += "\n" + raw_no_nl
                    in_traceback = True
                    continue

            in_traceback = False

        if not rows:
            df_empty = pd.DataFrame(columns=PARSED_COLUMNS)
            df_empty["timestamp"] = pd.to_datetime(df_empty["timestamp"])
            return df_empty

        df = pd.DataFrame(
            rows,
            columns=[
                "raw_line",
                "line_number",
                "timestamp_str",
                "level",
                "service",
                "endpoint",
                "latency_ms",
                "status_code",
                "message",
            ],
        )

        # Fast timestamp conversion
        ts_clean = df["timestamp_str"].str.replace(",", ".", regex=False)
        df["timestamp"] = pd.to_datetime(ts_clean, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
        if df["timestamp"].isna().any():
            df = df.dropna(subset=["timestamp"])

        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def engineer_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """Engineer temporal, rolling-window, and statistical features for Isolation Forest.

        Returns:
            Tuple of (augmented_dataframe, scaled_feature_matrix)
        """
        if df.empty:
            out_cols = PARSED_COLUMNS + FEATURE_COLUMNS + ["template"]
            empty_df = pd.DataFrame(columns=out_cols)
            empty_matrix = np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)
            return empty_df, empty_matrix

        df = df.copy()

        # 1. Point telemetry features
        df["is_error"] = (df["status_code"] >= 400).astype(int)
        df["severity_score"] = df["level"].map(lambda l: SEVERITY_MAP.get(l, 1)).astype(int)

        # 2. Vectorized rolling aggregations per microservice
        df["rolling_error_rate"] = (
            df.groupby("service")["is_error"]
            .transform(lambda s: s.rolling(window=20, min_periods=1).mean())
            .fillna(0.0)
        )

        df["rolling_latency_mean"] = (
            df.groupby("service")["latency_ms"]
            .transform(lambda s: s.rolling(window=20, min_periods=1).mean())
            .fillna(df["latency_ms"])
        )

        # 3. Vectorized service response time z-score
        svc_mean = df.groupby("service")["latency_ms"].transform("mean")
        svc_std = df.groupby("service")["latency_ms"].transform("std").fillna(1.0).replace(0.0, 1.0)
        df["latency_zscore"] = ((df["latency_ms"] - svc_mean) / svc_std).fillna(0.0).clip(-5.0, 25.0)

        # 4. Message template rarity (compute on unique messages for speed, then map)
        unique_msgs = df["message"].unique()
        template_map = {m: self.normalize_message_template(m) for m in unique_msgs}
        df["template"] = df["message"].map(template_map)

        template_counts = df["template"].value_counts().to_dict()
        total_logs = len(df)
        df["template_rarity"] = df["template"].map(
            lambda t: float(np.log((total_logs + 1.0) / (template_counts.get(t, 1) + 1.0)))
        )

        # 5. Extract and standardize numerical feature matrix
        feature_matrix = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        np.nan_to_num(feature_matrix, copy=False, nan=0.0, posinf=25.0, neginf=-5.0)

        scaled_features = self.scaler.fit_transform(feature_matrix)

        return df, scaled_features
