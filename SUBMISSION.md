# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Lavish Dixit
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11192
**GitHub Repository Link:** https://github.com/LavishDixit/Yubi-Assignment-
**Target Commit Hash:** FILL_AFTER_FINAL_COMMIT

## 1. Problem Definition
Continuously audit transcripts of autonomous voice agents (100,000 calls/day) for policy violations and safety breaches. A missed critical violation (asking for an OTP, threats, ignoring a do-not-call request) costs far more than a false alarm, so critical recall is the priority, and the system must never silently pass a call it could not audit.

## 2. Solution Approach with Use Case
1. A compliance team streams call transcripts (JSON) into the pipeline.
2. Layer 1 (YAML-configured deterministic rules) checks every call; Layer 2 (text classifier) catches paraphrases the rules miss.
3. Verdicts (`clean` / `violation` / `needs_review`) with evidence sentences go to SQLite; a report shows severity and per-policy counts.
4. Empty/malformed transcripts or component failures become `needs_review`, never `clean`.

Trade-offs: rules are fast and explainable but brittle; the classifier recovers paraphrases but is lexical; policies live in YAML so compliance can edit them without code changes.

## 3. User Interface Design
CLI report (`make run`) plus SQLite tables (`verdicts`, `violations`). No web UI.

## 4. System Architecture & Technical Approach
Eight policies: AI disclosure, credential requests, guaranteed returns, abuse/threats, do-not-call, recording notice, misleading info, calling hours. Text is NFKC-normalised, case-folded, and spaced letters collapsed ("O.T.P" → "otp"). Safe-context spans ("never share your OTP") are removed before matching, so a warning cannot mask a request in the same sentence.

Layer 2: TF-IDF (char 2–5-grams + word bigrams) with logistic regression over sentences. Chosen over transformers: no model download, ~4 s training, offline reproducible.

Pipeline: asyncio producer → bounded queues → batch workers → single SQLite writer (backpressure, no write contention). Batch scoring amortises sklearn's per-call overhead (≈3× faster).

## 5. Invariants, Concurrency & Edge Conditions
Invariants (102 tests): same call → same verdict; one row per call_id and re-runs insert nothing; every input yields exactly one stored row; a failing batch or classifier yields `needs_review`; Layer 2 never removes a rule finding; easy/obfuscated critical violations are never missed; batched equals per-call; thread and process execution agree.

Edge cases: None/int/empty/malformed transcripts, 500k-character turns (no regex blow-up), obfuscated credentials ("oh tee pee"), Devanagari, duplicate IDs, queue depth 1.

## 6. Empirical Benchmarks & Performance Metrics
Data: synthetic labelled calls (6,000 train, 5,000 test; hard-tier test phrases disjoint from training). Layer 1 → Layer 1+2: hard-tier recall 0.00 → 0.56; critical recall 0.66 → 0.84.

Precision/recall: credentials 1.00/1.00; returns 1.00/0.90; abuse 0.93/0.87; do-not-call 1.00/0.61; AI disclosure 0.66/1.00; recording and hours 1.00/1.00. Accuracy is identical on Linux/Python 3.12 and Windows/Python 3.13.

Speed (Windows, Python 3.13.11, 8 CPUs, single thread): Layer 1 2,404 calls/s (p50 0.38 ms, p99 0.94 ms); Layer 1+2 per call 330 calls/s, batched 958; full pipeline incl. SQLite 1,336 calls/s, so 100k calls ≈ 75 s.

Caveats: templates and rules share an author, so easy/obfuscated scores are optimistic; only 5–6 hard phrases per policy; no real transcripts.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: exclude-patterns trade rare misses for fewer false alarms; lexical classifier vs semantic understanding; the `needs_review` fail-safe raises human workload; SQLite simplicity vs write scale.

Unsolved: do-not-call recall 0.61 (held-out phrasings missed; "thank you, but…" passes the acknowledgement check); misleading-information policy is defined but undetected; no LLM-judge layer.

Bottlenecks at 10× (1M calls/day): Python's GIL. Four threads were slower (581 vs 1,199 calls/s); four processes gave only 1.2× (1,438 calls/s) due to serialization and start-up cost; SQLite has one writer. Remediation: sharded workers behind a queue (Kafka/SQS), Postgres, hashing vectoriser/ONNX, and an LLM judge only on flagged or sampled calls to cap cost.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) for design, code and review; I ran all code locally and in Docker. Flaws found:
1. The recording-notice regex allowed 15 characters between "call" and "record", missing "call quality ke liye record ho rahi hai" and "Call recorded hai". A labelled sample failed; I widened it and added regression tests.
2. The first evaluation drew hard-tier phrases from one list for train and test, inflating recall. I split them into disjoint sets.
3. scikit-learn 1.9.1 has no Python 3.12 wheel, so the Docker build would have failed. Checking wheels per platform led to 1.7.2.
4. Assumed thread workers would scale; benchmarks showed slowdown (GIL). I added a process executor and report its modest gain.
