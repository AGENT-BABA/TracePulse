"""Unit Tests for JSON Log Parsing, Multi-line Tracebacks, Regex Fallback, and Anomaly Fingerprinting."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.detector import LogAnomalyDetector
from src.parser import LogParser
from src.rca_engine import (
    IncidentGrouper,
    IncidentReport,
    RCAEngine,
    compute_fingerprint,
    deduplicate_anomalies,
    normalize_anomaly_template,
)


class TestStructuredJSONParsing:
    """Verifies JSON log parsing across common schemas and mixed formats."""

    def test_json_log_extraction_standard_fields(self):
        parser = LogParser()
        lines = [
            json.dumps({
                "timestamp": "2026-11-25T09:15:00.250Z",
                "level": "error",
                "service": "payment-gateway",
                "endpoint": "/api/v1/payments/process",
                "latency_ms": 4210.5,
                "status_code": 500,
                "message": "Transaction failed",
                "stack": "Traceback (most recent call last):\n  File 'pay.py', line 12\nRuntimeError: crash",
            }),
            json.dumps({
                "ts": "2026-11-25 09:15:01,100",
                "severity": "INFO",
                "app": "auth-service",
                "path": "/api/v1/health",
                "duration_ms": 22.0,
                "status": 200,
                "msg": "OK",
            }),
        ]

        df = parser.parse_lines(lines)
        assert len(df) == 2

        row0 = df.iloc[0]
        assert row0["service"] == "payment-gateway"
        assert row0["level"] == "ERROR"
        assert row0["status_code"] == 500
        assert row0["latency_ms"] == 4210.5
        assert "Transaction failed" in row0["message"]
        assert "RuntimeError: crash" in row0["message"]

        row1 = df.iloc[1]
        assert row1["service"] == "auth-service"
        assert row1["level"] == "INFO"
        assert row1["endpoint"] == "/api/v1/health"
        assert row1["status_code"] == 200

    def test_json_with_nested_error_and_epoch_timestamp(self):
        parser = LogParser()
        lines = [
            json.dumps({
                "time": 1795593000.123,
                "level": "CRITICAL",
                "service_name": "order-api",
                "msg": "Checkout aborted",
                "error": {
                    "message": "DB timeout",
                    "stacktrace": "at DbPool.acquire(DbPool.java:44)",
                },
            })
        ]

        df = parser.parse_lines(lines)
        assert len(df) == 1
        assert df.iloc[0]["service"] == "order-api"
        assert df.iloc[0]["status_code"] == 500
        assert "DB timeout" in df.iloc[0]["message"]
        assert "DbPool.acquire" in df.iloc[0]["message"]

    def test_mixed_json_and_regex_fallback(self):
        parser = LogParser()
        lines = [
            json.dumps({
                "timestamp": "2026-11-25T09:00:00.000Z",
                "level": "INFO",
                "service": "auth-service",
                "message": "JSON event",
                "latency_ms": 30.0,
                "status_code": 200,
            }),
            "2026-11-25 09:00:01,500 | WARN | order-api | /api/v1/orders | 140.00 | 200 | Regex fallback event",
            "{invalid json should fall back cleanly and be skipped if not regex",
        ]

        df = parser.parse_lines(lines)
        assert len(df) == 2
        assert list(df["service"]) == ["auth-service", "order-api"]
        assert df.iloc[1]["message"] == "Regex fallback event"


class TestMultilineTracebackGrouping:
    """Verifies multi-line Python/JVM stack traces attach to their parent log entry."""

    def test_python_traceback_grouped_into_single_entry(self):
        parser = LogParser()
        lines = [
            "2026-11-25 09:00:00,100 | INFO | auth-service | /api/v1/login | 32.00 | 200 | Healthy request",
            "2026-11-25 09:00:01,200 | ERROR | order-api | /api/v1/orders | 5200.00 | 500 | Unhandled exception in handler",
            "Traceback (most recent call last):",
            '  File "/app/handlers/order.py", line 88, in create_order',
            "    conn = pool.acquire(timeout=5.0)",
            '  File "/app/db/pool.py", line 41, in acquire',
            '    raise TimeoutError("Pool exhausted")',
            "TimeoutError: Pool exhausted",
            "2026-11-25 09:00:02,300 | INFO | auth-service | /api/v1/login | 28.00 | 200 | Next healthy request",
        ]

        df = parser.parse_lines(lines)
        # Traceback lines must NOT create extra rows
        assert len(df) == 3

        err_row = df.iloc[1]
        assert err_row["service"] == "order-api"
        assert "Traceback (most recent call last):" in err_row["message"]
        assert 'File "/app/handlers/order.py"' in err_row["message"]
        assert "TimeoutError: Pool exhausted" in err_row["message"]

        # Verify IsolationForest scores the traceback block as a single row, not 6 rows
        df_feat, matrix = parser.engineer_features(df)
        assert matrix.shape[0] == 3
        detector = LogAnomalyDetector(contamination=0.25, n_estimators=50)
        df_out, metrics = detector.fit_predict(df_feat, matrix)
        assert metrics["total_logs"] == 3

    def test_java_multiline_stacktrace_grouped(self):
        parser = LogParser()
        lines = [
            "2026-11-25 09:00:05,000 | CRITICAL | payment-gateway | /api/v1/pay | 9100.00 | 500 | Dispatch failed",
            "java.lang.OutOfMemoryError: Java heap space",
            "\tat com.pay.Dispatcher.processBatch(Dispatcher.java:102)",
            "\tat java.base/java.lang.Thread.run(Thread.java:833)",
            "Caused by: java.lang.IllegalStateException: Heap limit",
            "\tat com.pay.Allocator.alloc(Allocator.java:19)",
            "2026-11-25 09:00:06,000 | INFO | user-service | /api/v1/profile | 25.00 | 200 | Profile OK",
        ]

        df = parser.parse_lines(lines)
        assert len(df) == 2
        assert "java.lang.OutOfMemoryError: Java heap space" in df.iloc[0]["message"]
        assert "Caused by: java.lang.IllegalStateException" in df.iloc[0]["message"]
        assert "Allocator.java:19" in df.iloc[0]["message"]


class TestAnomalyFingerprintingAndDeduplication:
    """Verifies normalization, SHA-256 fingerprinting, occurrence counting, and single LLM call per fingerprint."""

    def test_dynamic_token_normalization_and_sha256_fingerprint(self):
        log_a = (
            "2026-11-25T09:01:10.123Z Connection failed from 10.24.1.8 "
            "req 550e8400-e29b-41d4-a716-446655440000 at ptr 0xdeadbeef retry 3 in 4500ms"
        )
        log_b = (
            "2026-11-25T09:09:55.987Z Connection failed from 192.168.99.12 "
            "req 123e4567-e89b-12d3-a456-426614174000 at ptr 0xcafebabe retry 12 in 7820ms"
        )

        norm_a = normalize_anomaly_template(log_a)
        norm_b = normalize_anomaly_template(log_b)

        assert "<TS>" in norm_a
        assert "<IP>" in norm_a
        assert "<UUID>" in norm_a
        assert "<HEX>" in norm_a
        assert "<NUM>" in norm_a
        assert norm_a == norm_b

        fp_a = compute_fingerprint(norm_a)
        fp_b = compute_fingerprint(norm_b)
        assert fp_a == fp_b
        assert fp_a == hashlib.sha256(norm_a.encode("utf-8")).hexdigest()
        assert len(fp_a) == 64

    def test_deduplicate_raw_anomalies_groups_occurrences(self):
        raw_anomalies = [
            "2026-11-25 09:00:01,100 | ERROR | order-api | Timeout HikariPool-1 active=49 wait_time=4100ms ip=10.0.0.1",
            "2026-11-25 09:00:02,200 | ERROR | order-api | Timeout HikariPool-1 active=50 wait_time=6200ms ip=10.0.0.2",
            "2026-11-25 09:00:03,300 | ERROR | order-api | Timeout HikariPool-1 active=48 wait_time=5300ms ip=10.0.0.3",
            "2026-11-25 09:01:00,000 | CRITICAL | payment-gateway | OutOfMemoryError at ptr 0x1a2b3c",
        ]

        groups = deduplicate_anomalies(raw_anomalies)
        assert len(groups) == 2
        assert groups[0].occurrence_count == 3
        assert groups[0].sample_raw_log == raw_anomalies[0]
        assert groups[1].occurrence_count == 1
        assert groups[1].sample_raw_log == raw_anomalies[3]

    def test_llm_called_once_per_unique_fingerprint_with_occurrence_count(self):
        # Two separate incident windows (> 60s apart) that share the exact same anomaly template
        df_anom = pd.DataFrame([
            {
                "timestamp": datetime(2026, 11, 25, 9, 0, 0),
                "service": "order-api",
                "latency_ms": 5100.0,
                "status_code": 503,
                "message": "Timeout waiting for connection from pool: HikariPool-1 (active=50, wait_time=4800ms)",
                "raw_line": "2026-11-25 09:00:00,000 | ERROR | order-api | /api/v1/orders | 5100.00 | 503 | Timeout waiting for connection from pool: HikariPool-1 (active=50, wait_time=4800ms)",
            },
            {
                "timestamp": datetime(2026, 11, 25, 9, 0, 2),
                "service": "order-api",
                "latency_ms": 5400.0,
                "status_code": 503,
                "message": "Timeout waiting for connection from pool: HikariPool-1 (active=49, wait_time=5200ms)",
                "raw_line": "2026-11-25 09:00:02,000 | ERROR | order-api | /api/v1/orders | 5400.00 | 503 | Timeout waiting for connection from pool: HikariPool-1 (active=49, wait_time=5200ms)",
            },
            # Separate window 5 minutes later with the exact same normalized pattern
            {
                "timestamp": datetime(2026, 11, 25, 9, 5, 0),
                "service": "order-api",
                "latency_ms": 6200.0,
                "status_code": 503,
                "message": "Timeout waiting for connection from pool: HikariPool-1 (active=50, wait_time=6000ms)",
                "raw_line": "2026-11-25 09:05:00,000 | ERROR | order-api | /api/v1/orders | 6200.00 | 503 | Timeout waiting for connection from pool: HikariPool-1 (active=50, wait_time=6000ms)",
            },
        ])

        incidents = IncidentGrouper.group_anomalies(df_anom, window_seconds=60)
        assert len(incidents) == 2
        assert incidents[0].fingerprint == incidents[1].fingerprint

        rca = RCAEngine(api_key="sk-valid-looking-key-for-test-1234567890")
        mock_report = IncidentReport(
            incident_id="INC-001",
            incident_title="Recurring HikariPool Saturation",
            severity="CRITICAL",
            root_cause="Recurring pool exhaustion (3 occurrences).",
            affected_components=["order-api", "HikariPool"],
            remediation_steps=["Step 1", "Step 2", "Step 3"],
            confidence_score=0.95,
        )

        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_parsed_resp = MagicMock()
            mock_parsed_resp.choices = [MagicMock()]
            mock_parsed_resp.choices[0].message.parsed = mock_report
            mock_client.beta.chat.completions.parse.return_value = mock_parsed_resp
            mock_openai_cls.return_value = mock_client

            reports = rca.analyze_all_incidents(incidents, force_heuristic=False)

            # Even though there are 3 anomalous logs across 2 incident windows,
            # they share 1 unique SHA-256 fingerprint -> LLM called EXACTLY ONCE.
            assert mock_client.beta.chat.completions.parse.call_count == 1
            assert len(reports) == 2
            assert reports[0].occurrence_count == 3
            assert reports[1].occurrence_count == 3
            assert reports[0].fingerprint == incidents[0].fingerprint

            # Verify occurrence count was passed in the prompt
            sent_messages = mock_client.beta.chat.completions.parse.call_args.kwargs["messages"]
            user_prompt = sent_messages[1]["content"]
            assert "Total Recurring Occurrence Count: 3" in user_prompt
