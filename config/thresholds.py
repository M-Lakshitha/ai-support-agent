# config/thresholds.py
# ─────────────────────────────────────────────────────────────────────────────
# ALL values here are STARTING points.
# Each one must be validated empirically during evaluation (Week 7).
# See evaluation/metrics.py → find_optimal_threshold() for the process.
# ─────────────────────────────────────────────────────────────────────────────

# ── Intent / Routing ──────────────────────────────────────────────────────────

# Starting point for escalation.
# Tune by plotting false_escalations vs missed_escalations across
# [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80] on your eval set.
ESCALATION_CONFIDENCE_THRESHOLD = 0.65

# Max turns before escalating — automation is failing if this is hit.
MAX_TURNS_BEFORE_ESCALATION = 8

# Consecutive failed resolution attempts before escalating.
MAX_FAILED_ATTEMPTS = 2

# ── Frustration Detection ─────────────────────────────────────────────────────

# Composite score above which the agent escalates for user frustration.
# Score = 0.4 * keyword_score + 0.6 * sentiment_trend_score
# Tune after running on your edge_cases dataset.
FRUSTRATION_ESCALATION_THRESHOLD = 0.70

# ── High-Value Order Escalation ───────────────────────────────────────────────

# Orders above this amount (in smallest currency unit, e.g. paise / cents)
# get escalated to a human for mutations (cancel, refund).
# Adjust to your test data range.
HIGH_VALUE_ORDER_THRESHOLD = 1_000_000  # e.g. ₹10,000 in paise

# ── RAG Pipeline ─────────────────────────────────────────────────────────────

# Starting K — tune via hit_rate/MRR evaluation across [1,2,3,4,5,7,10].
# See evaluation/metrics.py → evaluate_k_values()
RAG_TOP_K = 3

# If the best retrieved chunk similarity is below this, don't attempt to
# answer — escalate instead. Prevents hallucination on irrelevant retrieval.
# Tune on your RAG test set.
RAG_MIN_SIMILARITY_THRESHOLD = 0.72

# Chunk size and overlap — tune via chunking eval.
# Sentence-aware chunking uses these as soft limits.
RAG_CHUNK_MAX_TOKENS = 300
RAG_CHUNK_OVERLAP_SENTENCES = 2

# ── Retry / Performance ───────────────────────────────────────────────────────

# Exponential backoff: attempt 0→1s, 1→2s, 2→4s
MEDUSA_MAX_RETRIES = 3
MEDUSA_TIMEOUT_SECONDS = 10

# Target latency for user-facing response (ms)
TARGET_RESPONSE_LATENCY_MS = 3000
