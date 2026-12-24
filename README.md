# TracePulse: Hybrid ML & LLM Log Anomaly Root-Cause Analyzer

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/ML-Isolation%20Forest-orange?logo=scikit-learn)
![Pydantic](https://img.shields.io/badge/Schema-Pydantic%20v2-e92063)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)
![Tests](https://img.shields.io/badge/Tests-39%2F39%20Passing-brightgreen?logo=pytest)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions)
![License](https://img.shields.io/badge/License-MIT-purple)

**TracePulse** is a two-stage log anomaly detection and root-cause analysis (RCA) pipeline. Instead of sending raw log streams directly to an LLM, it uses fast unsupervised ML (**Isolation Forest**), **SHA-256 template fingerprinting**, and **local PII/secret redaction** to collapse repetitive noise first — invoking an OpenAI-compatible LLM only once per unique deduplicated anomaly cluster, with strict **Pydantic** schema validation and an offline heuristic fallback.

Includes a pipe-friendly **CLI** (`stdin` or file, text or JSON output), an interactive **Streamlit dashboard**, a **real-world Loghub (`BGL_2k`) benchmark**, a **50,000-log load test**, and **CI automation**.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["Stage 0: Multi-Format Ingestion"]
        A["JSON Logs / Pipe-Delimited Logs / stdin"] --> B["Parser + Multi-Line Traceback Grouper"]
    end

    subgraph Features["Stage 1: Vectorized Feature Engineering"]
        B --> C1["Latency, Status Error Flag, Severity Score"]
        B --> C2["Per-Service Rolling Error Rate & Latency Mean (w=20)"]
        B --> C3["Per-Service Latency Z-Score & Template Rarity"]
        C1 & C2 & C3 --> D["StandardScaler Feature Matrix"]
    end

    subgraph ML["Stage 2: Unsupervised Anomaly Detection"]
        D --> E["Isolation Forest (n_estimators=150, contamination tunable)"]
        E --> F["Normalized Anomaly Severity (0.0 - 1.0)"]
    end

    subgraph Dedup["Stage 3: Clustering, Fingerprinting & Privacy"]
        F --> G["60s Temporal Window Grouper per Service"]
        G --> H["Token Normalization (<TS>, <UUID>, <IP>, <HEX>, <NUM>)"]
        H --> I["SHA-256 Fingerprinting + Occurrence Counting"]
        I --> J["Local PII & Secret Redactor (Keys, JWTs, Emails, SSNs)"]
    end

    subgraph RCA["Stage 4: Structured RCA Engine"]
        J --> K{"API Key Configured & Live Mode?"}
        K -- "Yes" --> L["OpenAI-Compatible LLM (Pydantic IncidentReport + Untrusted-Data Delimiters)"]
        K -- "No / API Error" --> M["Deterministic Offline Heuristic Fallback"]
    end

    subgraph Out["Stage 5: Interfaces"]
        L & M --> N["Streamlit Dashboard (Altair Timeline, Cards, CSV Export)"]
        L & M --> O["CLI (text / JSON for piping to jq)"]
    end
```

---

## Key Engineering Highlights

1. **JSON + Regex Parsing with Multi-Line Traceback Grouping (`src/parser.py`)**
   - Attempts structured JSON parsing per line first (handles `timestamp`/`ts`/`@timestamp`, `level`/`severity`, `service`/`app`, `latency_ms`/`duration_ms`, `status_code`, `message`, nested `error`/`stack`/`traceback`), falling back to compiled regex parsing for pipe-delimited logs.
   - Attaches Python `Traceback (most recent call last):` blocks, indented frames, JVM `at ...` traces, and `Caused by:` chains to their parent log entry so a single crash is scored once instead of producing false anomalies per stack frame.
2. **Vectorized Feature Engineering & Anomaly Detection (`src/parser.py`, `src/detector.py`)**
   - Computes 7 features: `latency_ms`, `is_error`, `severity_score`, `rolling_error_rate` (20-log window per service), `rolling_latency_mean`, per-service `latency_zscore`, and inverse log-frequency `template_rarity`.
   - Template normalization runs over unique messages only; rolling metrics and z-scores use pandas `groupby().transform()`.
3. **SHA-256 Anomaly Fingerprinting & Token Savings (`src/rca_engine.py`)**
   - Normalizes dynamic tokens (`<TS>`, `<UUID>`, `<IP>`, `<HEX>`, entity IDs, `<NUM>`) and computes a deterministic SHA-256 fingerprint.
   - Groups identical anomalies across windows with their occurrence count and a sample raw log so the LLM is invoked **at most once per unique fingerprint**.
4. **Local PII/Secret Redaction & Prompt-Injection Defense (`src/sanitizer.py`, `src/rca_engine.py`)**
   - Scrubs Bearer tokens, JWTs, common API keys (`sk-`, `ghp_`, `xox*`, `AKIA`, `AIza`), `password=`/`secret=`/`api_key=` assignments, emails, SSNs, and card-like digit sequences locally before any payload leaves the host (optional IPv4 redaction toggle/flag).
   - Wraps raw log samples inside `<untrusted_log_telemetry>` delimiters and instructs the LLM to treat log contents strictly as untrusted data.
5. **Pydantic-Validated Structured Outputs + Offline Fallback (`src/rca_engine.py`)**
   - Validates LLM responses against `IncidentReport` (`incident_title`, `severity`, `root_cause`, `affected_components`, 3 `remediation_steps`, `confidence_score`, `fingerprint`, `occurrence_count`, `pii_redactions`).
   - Falls back cleanly to a deterministic rule-based analyzer when no API key is configured, on timeouts/429s, or on malformed JSON responses. *(Note: the heuristic fallback matches common demo patterns like HikariPool saturation, 401 bursts, and JVM OOM; novel production errors require live LLM mode.)*

---

## Real-World Benchmark: Loghub `BGL_2k.log`

Evaluated via `python benchmarks/evaluate_loghub.py` on **2,000 real IBM BlueGene/L supercomputer logs** (`logpai/loghub`, **143 ground-truth anomalies / 7.15%**) — comparing TracePulse's `IsolationForest` against two simple baselines. Because BGL does not contain HTTP request latency, `latency_ms` is set to `0.0`, testing severity, rolling error rate, and template rarity features directly.

| Method | Precision | Recall | F1 | FPR | AUROC | Flagged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rule (`ERROR`/`CRITICAL`)** | 0.362 | **1.000** | **0.532** | 0.136 | **0.945** | 395 |
| **Template Rarity (top 7%)** | 0.075 | 0.133 | 0.096 | 0.126 | 0.697 | 252 |
| **IsolationForest (`c=0.03`)** | 0.333 | 0.140 | 0.197 | **0.021** | 0.894 | 60 |
| **IsolationForest (`c=0.07`)** | 0.295 | 0.287 | 0.291 | 0.053 | 0.894 | 139 |
| **IsolationForest (`c=0.10`)** | 0.261 | 0.364 | 0.304 | 0.079 | 0.894 | 199 |

**Key findings (and honest trade-offs):**
- **Template rarity alone is weak** (`0.096` F1, `0.697` AUROC) — confirming that *statistically rare does not equal operationally critical*.
- **Explicit severity rules beat unsupervised ML on recall** (`1.000` vs `0.287`) on BGL because BGL's human labels correlate heavily with severity tags — *at the cost of a 2.6× higher false-positive rate* (`13.6%` vs `5.3%`, flagging 395 vs 139 rows).
- **Deduplication drives massive LLM savings:** On the 139 anomalies flagged at `c=0.07`, SHA-256 fingerprinting collapsed **139 logs → 55 unique fingerprints (60.43% fewer LLM calls)**.
- **Estimated token reduction** (~4 chars/token heuristic):
  - vs. **all 2,000 raw logs:** `78,967 → 4,605` tokens (**94.17% saved**)
  - vs. **flagged anomalies only:** `6,959 → 4,605` tokens (**33.83% saved**)

---

## High-Volume Load Benchmark (50,160 Synthetic Logs)

Measured on local workstation hardware via `pytest -v -s tests/test_load.py` (`tracemalloc` peak heap tracking):

| Pipeline Stage | Latency | Throughput | SLA |
| :--- | ---: | ---: | :--- |
| 1. Log Parsing (JSON fast-path + regex) | 1.143s | 43,883 logs/s | — |
| 2. Feature Engineering & Scaling | 1.460s | 34,364 logs/s | — |
| *Combined Parse + Features* | *2.603s* | *19,272 logs/s* | Pass (< 3.0s) |
| 3. `IsolationForest` (Fit + Predict) | 1.738s | 28,864 logs/s | Pass (< 2.0s) |
| 4. Incident Clustering, Fingerprinting, Redaction & RCA | 0.562s | 89,277 logs/s | Pass (< 1.0s) |
| **Total End-to-End Pipeline** | **4.902s** | **10,231.8 logs/s** | **Pass (< 6.0s)** |
| Peak Traced Heap Memory | **30.84 MB** | Stable over 5 batches | Pass (< 25 MB growth) |

*Note: On the default 1,549-line synthetic dataset (`data/sample_logs.log`), all 3 injected failure clusters (DB pool saturation, 401 auth burst, JVM OOM) are detected and grouped into 3 incidents; those synthetic results are used only for smoke verification, not as accuracy claims.*

---

## Architectural Trade-Offs & Limitations

- **Why Isolation Forest has limits on logs:** Unsupervised outlier scoring conflates *uncommon* with *broken*, requires tuning `contamination`, and is sensitive to baseline drift after deployments or traffic shifts. On systems with strong latency/status signals it is useful alongside rules; on text-only logs, explicit severity rules can outperform it on recall (as shown in the `BGL_2k` benchmark above).
- **Batch-only & single-node:** Currently processes uploaded files or `stdin` in memory via `pandas`. It is not a streaming daemon and does not correlate across metrics, distributed traces, Kubernetes events, or Git deploy history.
- **Approximate token counter:** Uses a deterministic `len(text) / 4` heuristic rather than `tiktoken` to keep dependencies lightweight.
- **How I would evolve this for production scale:** Replace in-memory batch ingestion with OpenTelemetry Collector → Kafka/Redpanda → streaming template mining (e.g., Drain3) + ClickHouse/Loki/Parquet storage; pair deterministic alert rules with supervised/feedback-tuned scoring; and replace single-shot LLM calls with a read-only agentic investigator querying live metrics, traces, and recent deploys.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/AGENT-BABA/TracePulse.git
cd TracePulse
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional LLM Configuration
Copy `.env.example` to `.env` and fill in any OpenAI-compatible endpoint (OpenAI, OpenRouter, or local Ollama):
```env
OPENAI_API_KEY=sk-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL_NAME=gpt-4o-mini
```
Without an API key, TracePulse runs in offline deterministic heuristic mode.

### 3. CLI Usage (Pipe-Friendly)
```bash
# Analyze a log file (text summary)
python -m src.cli data/sample_logs.log

# Output structured JSON (pipeable to jq)
python -m src.cli data/sample_logs.log --format json --contamination 0.03

# Read directly from stdin with strict IP redaction
cat app.log | python -m src.cli - --redact-ips

# Enable configured live LLM endpoint
python -m src.cli data/sample_logs.log --llm
```

### 4. Streamlit Dashboard
```bash
streamlit run app.py
```

### 5. Tests & Real-World Benchmark
```bash
pytest -v -s
python benchmarks/evaluate_loghub.py
```

---

## Repository Structure

```text
TracePulse/
├── .github/workflows/ci.yml      # GitHub Actions CI (Python 3.11 & 3.12)
├── .env.example                  # LLM endpoint configuration template
├── LICENSE                       # MIT License
├── requirements.txt              # Runtime + pytest dependencies
├── README.md                     # Architecture, benchmarks, trade-offs & usage
├── INTERVIEW_PREP.md             # Deep study guide & Backend / AI-ML interview Q&A
├── app.py                        # Interactive Streamlit dashboard
├── benchmarks/
│   ├── evaluate_loghub.py        # BGL_2k evaluation vs. rule & rarity baselines
│   └── results.json              # Saved reproducible benchmark metrics
├── data/
│   ├── sample_logs.log           # Default synthetic microservice logs
│   └── bgl_2k.log                # Cached logpai/loghub BGL_2k dataset
├── src/
│   ├── __init__.py
│   ├── cli.py                    # Pipe-friendly CLI (file/stdin, text/json)
│   ├── log_generator.py          # Synthetic log generator (3 injected fault clusters)
│   ├── parser.py                 # JSON + regex parser, traceback grouper, features
│   ├── detector.py               # Isolation Forest scoring & latency profiling
│   ├── sanitizer.py              # Local PII/secret redaction & token estimation
│   └── rca_engine.py             # Windowing, SHA-256 fingerprinting & Pydantic RCA
└── tests/
    ├── test_edge_cases.py        # Empty, corrupted, single-row, flood & LLM errors
    ├── test_load.py              # 50k-log throughput & memory stability benchmark
    ├── test_parser_and_dedup.py  # JSON, tracebacks, regex fallback & fingerprinting
    ├── test_sanitizer_and_cli.py # PII scrubbing, prompt-injection defense & CLI
    └── test_ui.py                # Headless Streamlit AppTest checks
```

## License
MIT License — see [LICENSE](LICENSE).
