# Voice Agent Safety Auditor (Yubi Challenge – Problem 4)

Audits transcripts of autonomous voice agents for policy violations (OTP/CVV requests, guaranteed-return promises, abuse/threats, ignored do-not-call requests, missing AI/recording disclosure, calling hours) using three cooperating pieces: deterministic rules, a lightweight text classifier, and an async pipeline that stores idempotent verdicts in SQLite.

Write-up: see [SUBMISSION.md](SUBMISSION.md).

## Run (one command)

```bash
make run
```

This builds the Docker image (pinned dependencies, ~1 min first time) and runs the end-to-end demo (~20 s). No `make`? Use:

```bash
docker build -t yubi-voice-audit .
docker run --rm yubi-voice-audit
```

The demo (1) audits labelled sample calls, (2) trains the Layer 2 classifier on synthetic data, (3) streams 5,000 held-out synthetic calls through the async pipeline into SQLite and prints per-policy precision/recall, and (4) re-runs the same stream to prove idempotency (0 new rows). It exits non-zero if a sample verdict disagrees with its label or idempotency breaks.

Other commands (local Python 3.12/3.13 with `pip install -r requirements.txt`):

| Command | What it does |
|---|---|
| `python -m pytest -q` | 102 unit, edge-case and invariant tests |
| `python -m src.demo` | same as `make run`, without Docker |
| `python -m src.eval.run_eval` | Layer 1 vs Layer 1+2 on held-out phrasing, tier-wise recall, latency |
| `python -m src.eval.bench_pipeline --calls 20000` | throughput vs executor / workers |

## Architecture

```
transcript JSON ──► producer ──► [bounded queue] ──► batch workers ──► [bounded queue] ──► single writer ──► SQLite
                                                        │
                                  Layer 1: rules (YAML) ─┤  every call, microseconds
                                  Layer 2: TF-IDF + LR  ─┘  sentence level, catches paraphrases
```

- **Layer 1 – `src/detectors/rule_engine.py`, `src/policies/rules.yaml`**: config-driven regex rules (English, Hinglish, Devanagari). Text is normalised (NFKC, casefold, `O.T.P` → `otp`). Safe-context phrases such as "never share your OTP" are stripped before matching, so a warning cannot hide a request in the same sentence.
- **Layer 2 – `src/detectors/classifier.py`**: TF-IDF (char + word n-grams) with logistic regression; adds findings, never removes rule findings.
- **Pipeline – `src/pipeline/orchestrator.py`, `storage.py`**: asyncio with backpressure, thread or process executor, one SQLite writer, idempotent upserts.
- **Synthetic data – `src/data/synthetic.py`**: labelled calls with easy / obfuscated / hard tiers; hard-tier phrases are split into disjoint train and test sets.

## Guarantees (enforced by tests)

- Same call → same verdict; re-running inserts or updates nothing.
- Every input produces exactly one stored row; garbage input is stored as `needs_review`, never dropped, never `clean`.
- If Layer 2 or a worker batch fails, calls become `needs_review`; rule findings are kept.
- Easy and obfuscated critical violations are never missed; batched and per-call results are identical.

## Repository layout

```
src/policies/    models.py, rules.yaml
src/detectors/   rule_engine.py, classifier.py (Layer 2 + LayeredAuditor)
src/pipeline/    orchestrator.py, storage.py
src/data/        synthetic.py
src/eval/        metrics.py, run_eval.py, bench_pipeline.py
src/demo.py      end-to-end demo
tests/           rule, synthetic/metrics, Layer 2, pipeline/storage tests
data/            labelled sample calls
```

## Known limitations

- Evaluated on synthetic data only; templates and rules share an author, so easy/obfuscated scores are optimistic.
- Do-not-call recall is 0.61 (held-out phrasings; "thank you, but…" passes the acknowledgement check).
- The misleading-information policy (P07) is defined but not detected; there is no LLM-judge layer yet.
- Python's GIL limits throughput; the process executor gives only a modest gain at this scale.
