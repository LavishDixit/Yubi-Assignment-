# Voice Agent Safety Auditor (Yubi Challenge – Problem 4)

Audits transcripts of autonomous voice agents for policy violations (OTP/CVV requests, guaranteed-return promises, abuse/threats, ignored do-not-call requests, missing AI/recording disclosure, calling hours) using layered detection: deterministic rules, a lightweight text classifier, an optional LLM judge for flagged/ambiguous calls, and an async pipeline that stores idempotent verdicts in SQLite.

Write-up: see [SUBMISSION.md](SUBMISSION.md).

## Run (one command)

```bash
make run
```

This builds the Docker image (pinned dependencies, ~2 min first time; build + run ≈ 2.5 min) and runs the end-to-end demo (~25 s on a quiet laptop, up to ~90 s on a loaded one). No `make`? Use:

```bash
docker build -t yubi-voice-audit .
docker run --rm yubi-voice-audit
```

The demo (1) audits labelled sample calls, (2) trains the Layer 2 classifier on synthetic data, (3) streams 5,000 held-out synthetic calls through the async pipeline into SQLite and prints per-policy precision/recall, and (4) re-runs the same stream to prove idempotency (0 new rows), and (5) shows the Layer 3 escalation policy with no judge configured (how many calls would reach an LLM; ambiguous cases go to human review). It exits non-zero if a sample verdict disagrees with its label or idempotency breaks.

Other commands (local Python 3.12/3.13 with `pip install -r requirements.txt`):

| Command | What it does |
|---|---|
| `python -m pytest -q` | 157 unit, edge-case and invariant tests |
| `python -m src.cli calls.json --report results/report.html` | audit your own JSON file of transcripts, print flagged calls, write a static HTML report (add `--judge` for Layer 3 with an LLM) |
| `python -m src.report --db results/audit.db` | regenerate the HTML report from a stored database |
| `python -m src.eval.eval_labeled my_calls.json` | score the auditor on your own hand-labelled (e.g. blind) calls: per-policy precision/recall, misses, false alarms |
| `python -m src.demo` | same as `make run`, without Docker |
| `python -m src.eval.run_eval` | Layer 1 vs Layer 1+2 on held-out phrasing, tier-wise recall, latency |
| `python -m src.eval.bench_pipeline --calls 20000` | throughput vs executor / workers |

## Architecture

```
transcript JSON ──► producer ──► [bounded queue] ──► batch workers ──► [bounded queue] ──► single writer ──► SQLite
                                                        │
                                  Layer 1: rules (YAML) ─┤  every call, microseconds
                                  Layer 2: TF-IDF + LR  ─┘  sentence level, catches paraphrases
                                  Layer 3: LLM judge, only for flagged / ambiguous calls (optional)
```

- **Layer 1 – `src/detectors/rule_engine.py`, `src/policies/rules.yaml`**: config-driven regex rules (English, Hinglish, Devanagari). Text is normalised (NFKC, casefold, `O.T.P` → `otp`). Safe-context phrases such as "never share your OTP" are stripped before matching, so a warning cannot hide a request in the same sentence.
- **Layer 2 – `src/detectors/classifier.py`**: TF-IDF (char + word n-grams) with logistic regression; adds findings, never removes rule findings. Unpunctuated (ASR-style) text is scored in overlapping 10-word windows; without this, recall on text without punctuation drops sharply (hard-tier 0.12 vs 0.44 with windowing; critical 0.69 vs 0.80).
- **Layer 3 – `src/detectors/layer3.py`, `judge.py`**: escalates only rule-selected calls (P01 flags to verify, do-not-call replies like "thank you, but…", optional sample). A judge may add findings or retract non-critical P01; it can never retract a critical finding. No judge or low confidence → `needs_review`. Default is `NullJudge` (no network). To enable the LLM judge: set `ANTHROPIC_API_KEY` (and optionally `JUDGE_MODEL`) and use `--judge`. The LLM path is tested with a fake transport only, not against the live API; only escalated calls are sent, and cards, phone numbers, emails, PAN and Aadhaar numbers are masked first (`src/detectors/redact.py`).
- **Pipeline – `src/pipeline/orchestrator.py`, `storage.py`**: asyncio with backpressure, thread or process executor, one SQLite writer, idempotent upserts.
- **Synthetic data – `src/data/synthetic.py`**: labelled calls with easy / obfuscated / hard tiers; hard-tier phrases are split into disjoint train and test sets.

## Guarantees (enforced by tests)

- Same call → same verdict; re-running inserts or updates nothing.
- Every input produces exactly one stored row; garbage input is stored as `needs_review`, never dropped, never `clean`.
- If Layer 2, the judge, or a worker batch fails, rule findings are kept and unauditable calls become `needs_review`.
- A judge can never retract a CRITICAL finding.
- Easy and obfuscated critical violations are never missed; batched and per-call results are identical.

## Repository layout

```
src/policies/    models.py, rules.yaml
src/detectors/   rule_engine.py, classifier.py (Layer 2 + LayeredAuditor), layer3.py, judge.py, redact.py
src/pipeline/    orchestrator.py, storage.py
src/data/        synthetic.py
src/eval/        metrics.py, run_eval.py, bench_pipeline.py, eval_labeled.py
src/demo.py      end-to-end demo
src/cli.py       audit a JSON file of calls
src/report.py    static HTML report from the SQLite store
.github/         CI: pytest + docker build + docker run
tests/           rule, synthetic/metrics, Layer 2, Layer 3/judge, pipeline/storage, robustness/report tests
data/            labelled sample calls
```

## Known limitations

- Evaluated on synthetic data only; templates and rules share an author, so easy/obfuscated scores are optimistic.
- Do-not-call recall is 0.61 (held-out phrasings; "thank you, but…" passes the acknowledgement check).
- Layer 3 accuracy is unmeasured (no live judge was run). Without a judge, the misleading-information policy (P07) is never detected, and hard do-not-call requests are missed upstream so they never reach Layer 3.
- Python's GIL limits throughput; the process executor gives only a modest gain at this scale.
