# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Lavish Dixit

**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11192

**GitHub Repository Link:** https://github.com/LavishDixit/Yubi-Assignment-

**Target Commit Hash:** 3ae8ec0b7db143d5eb2c594a3c5f155453bedf3c (last code commit; later commit changes only docs)

## 1. Problem Definition
Audit transcripts of autonomous voice agents (100,000 calls/day) for policy violations. A missed critical violation (OTP requests, threats, ignored do-not-call) costs far more than a false alarm, so critical recall comes first, and an unauditable call must never pass silently.

## 2. Solution Approach with Use Case
1. Call transcripts (JSON) stream into the pipeline.
2. Layer 1 (YAML rules) checks every call; Layer 2 (classifier) catches paraphrases; Layer 3 escalates only flagged or ambiguous calls to an optional LLM judge.
3. Verdicts (`clean` / `violation` / `needs_review`) with evidence go to SQLite, with severity and per-policy reports.
4. Empty transcripts, component failures, and ambiguous cases with no judge become `needs_review`, never `clean`.

Trade-offs: rules are fast but brittle; the classifier is lexical; YAML policies need no code changes.

## 3. User Interface Design
CLI (`make run`, `python -m src.cli calls.json`), SQLite tables, and a static HTML report (`--report`). No web app.

## 4. System Architecture & Technical Approach
Eight policies: AI disclosure, credential requests, guaranteed returns, abuse/threats, do-not-call, recording notice, misleading info, calling hours. Text is NFKC-normalised, case-folded, spaced letters collapsed ("O.T.P" → "otp"). Safe-context spans ("never share your OTP") are stripped before matching, so a warning cannot mask a request.

Layer 2: TF-IDF (char + word n-grams) with logistic regression per sentence (unpunctuated text scored in 10-word windows): no model download, ~4 s training.

Layer 3: rule-selected calls only (P01 flags, ambiguous do-not-call replies, optional sample) go to an LLM judge (stdlib HTTP, transcript treated as untrusted). It may add findings or retract non-critical P01 only; text sent to it is PII-masked.

Pipeline: asyncio producer → bounded queues → batch workers → single SQLite writer. Batching is ≈3× faster.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (157 tests): same call → same verdict; one row per call_id, re-runs insert nothing; no input is dropped; failing batch, classifier or judge never drops calls or rule findings; a judge can never retract a critical finding; easy/obfuscated critical violations are never missed; batched equals per-call; thread and process execution agree.

Edge cases: None/empty/malformed transcripts, 500k-character turns, obfuscated credentials ("oh tee pee"), unpunctuated text, duplicate IDs, prompt-injection text, malformed judge JSON, HTML injection in reports.

## 6. Empirical Benchmarks & Performance Metrics
Synthetic labelled calls (6,000 train, 5,000 test; hard-tier test phrases disjoint from training). Layer 1 → 1+2: hard-tier recall 0.00 → 0.56; critical recall 0.66 → 0.84. Precision/recall: credentials 1.00/1.00; returns 1.00/0.90; abuse 0.93/0.87; do-not-call 1.00/0.61; AI disclosure 0.66/1.00; recording, hours 1.00/1.00. Identical on Linux/Python 3.12 and Windows/Python 3.13. Without punctuation (ASR-style), hard recall falls to 0.12 and critical to 0.69; windowing restores 0.44 and 0.80.

Speed (Windows, Python 3.13.11, 8 CPUs): Layer 1 2,404 calls/s (p50 0.38 ms, p99 0.94 ms); Layer 1+2 batched 958 calls/s; pipeline incl. SQLite 279–1,336 calls/s across runs (machine load): 100k calls ≈ 75–360 s.

Layer 3 (no API key; judge never ran): 12.9% of calls (≈12,900 per 100k) would be escalated, mostly P01 checks. Judge accuracy is unmeasured (fake-transport tests only).

Caveats: templates and rules share an author, so easy/obfuscated scores are optimistic; no real transcripts.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: exclude-patterns trade rare misses for fewer false alarms; `needs_review` adds human workload.

Unsolved: do-not-call recall 0.61 (held-out phrasings are missed upstream, so Layer 3 is never reached); misleading-info is checked only on judge-sampled calls.

At 10× (1M calls/day) the bottleneck is Python's GIL: four threads were slower (581 vs 1,199 calls/s); four processes gave only 1.2× (1,438) from serialization and start-up cost; SQLite has one writer. Remediation: sharded workers behind a queue, Postgres, hashing vectoriser, judge capped per batch.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) for design, code and review; I ran everything locally and in Docker. Flaws:
1. The recording-notice regex allowed only 15 characters between "call" and "record", missing "call quality ke liye record ho rahi hai"; a labelled sample caught it; I widened it.
2. The first evaluation used one hard-phrase list for train and test, inflating recall; I split them.
3. scikit-learn 1.9.1 has no Python 3.12 wheel, so Docker would fail; checking wheels led to 1.7.2.
4. Assumed threads would scale; benchmarks showed a slowdown (GIL), so I added a process executor.
5. The AI claimed a mock judge would raise do-not-call recall; tracing showed those requests are never detected, so Layer 3 became escalation plus safe fallback, with no accuracy claim.
6. Synthetic data was fully punctuated, hiding ASR fragility; stripping punctuation exposed it and I added windowing.
