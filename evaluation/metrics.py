# evaluation/metrics.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: compute all evaluation metrics from logged records.
# Run this after every significant change.
# Every tunable threshold in config/thresholds.py has a function here
# that tells you empirically what the right value is.
# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Evaluation record — logged per conversation turn ─────────────────────────

@dataclass
class EvalRecord:
    # Identity
    session_id:          str
    turn_id:             str
    user_message:        str

    # Detection layer
    predicted_intent:    str   = ""
    true_intent:         str   = ""
    intent_correct:      bool  = False
    confidence:          float = 0.0
    predicted_entities:  dict  = field(default_factory=dict)
    true_entities:       dict  = field(default_factory=dict)
    entity_exact_match:  bool  = False

    # Routing
    route_taken:         str   = ""

    # RAG (when route=RAG)
    retrieved_doc_ids:   list  = field(default_factory=list)
    expected_doc_id:     str   = ""
    retrieval_hit:       bool  = False
    retrieval_rank:      int   = 0    # 0 = not found
    answer_faithfulness: float = 0.0  # from RAGAS

    # Tool execution (when route=TOOL)
    tool_called:         str   = ""
    expected_tool:       str   = ""
    tool_correct:        bool  = False
    plan_completed:      bool  = False

    # End-to-end
    conversation_resolved: bool = False
    turns_to_resolution:   int  = 0
    was_escalated:         bool = False
    should_have_escalated: bool = False

    # Performance
    latency_ms:          float = 0.0
    llm_calls_made:      int   = 0
    estimated_cost_usd:  float = 0.0


# ── Core metric computations ──────────────────────────────────────────────────

def compute_all_metrics(records: list[EvalRecord]) -> dict:
    """Compute the full metric report from a list of eval records."""
    if not records:
        return {}

    rag_records  = [r for r in records if r.route_taken == "RAG"]
    tool_records = [r for r in records if r.route_taken == "TOOL_EXECUTION"]
    resolved     = [r for r in records if r.conversation_resolved]

    return {
        # ── Intent Classification
        "intent_accuracy":      _mean(r.intent_correct for r in records),
        "intent_f1_per_class":  _f1_per_class(records),
        "avg_confidence":       _mean(r.confidence for r in records),

        # ── Entity Extraction
        "entity_exact_match_rate": _mean(r.entity_exact_match for r in records),

        # ── RAG
        "rag_hit_rate":         _mean(r.retrieval_hit for r in rag_records) if rag_records else None,
        "rag_mrr":              _mrr(rag_records) if rag_records else None,
        "rag_faithfulness":     _mean(r.answer_faithfulness for r in rag_records) if rag_records else None,

        # ── Tool Execution
        "tool_selection_accuracy": _mean(r.tool_correct for r in tool_records) if tool_records else None,
        "plan_completion_rate":    _mean(r.plan_completed for r in tool_records) if tool_records else None,

        # ── End-to-End
        "task_completion_rate":    _mean(r.conversation_resolved for r in records),
        "avg_turns_to_resolution": _mean(r.turns_to_resolution for r in resolved) if resolved else None,
        "escalation_precision":    _escalation_precision(records),
        "escalation_recall":       _escalation_recall(records),

        # ── Quality
        "hallucination_rate":      None,  # requires LLM-as-judge — see evaluate_hallucination()

        # ── Performance
        "avg_latency_ms":          _mean(r.latency_ms for r in records),
        "p95_latency_ms":          _percentile([r.latency_ms for r in records], 95),
        "avg_llm_calls_per_turn":  _mean(r.llm_calls_made for r in records),
        "avg_cost_per_turn_usd":   _mean(r.estimated_cost_usd for r in records),
        "total_records":           len(records),
    }


# ── Threshold tuning ──────────────────────────────────────────────────────────

def find_optimal_threshold(records: list[EvalRecord]) -> dict:
    """
    Find the optimal ESCALATION_CONFIDENCE_THRESHOLD.
    Tests thresholds from 0.50 to 0.85 in 0.05 steps.
    Plots false escalations (unnecessary) vs missed escalations (dangerous).
    Pick the threshold where both are acceptably low.

    Returns a dict with results per threshold.
    Update config/thresholds.py → ESCALATION_CONFIDENCE_THRESHOLD with winner.
    """
    thresholds = [round(t * 0.05 + 0.50, 2) for t in range(8)]  # 0.50 to 0.85
    results = {}

    for threshold in thresholds:
        unnecessary = 0   # escalated but didn't need to (false positive)
        missed       = 0  # should have escalated but didn't (false negative)
        correct      = 0

        for r in records:
            predicted_escalate = r.confidence < threshold
            if predicted_escalate and not r.should_have_escalated:
                unnecessary += 1
            elif not predicted_escalate and r.should_have_escalated:
                missed += 1
            else:
                correct += 1

        results[threshold] = {
            "unnecessary_escalations": unnecessary,
            "missed_escalations":      missed,
            "correct_decisions":       correct,
            "accuracy":                correct / len(records) if records else 0,
        }

    return results


def evaluate_k_values(test_queries: list[dict], pipeline) -> dict:
    """
    Evaluate RAG hit rate and MRR across K values.
    test_queries: [{"query": "...", "expected_doc_id": "..."}]

    Returns results per K value.
    Update config/thresholds.py → RAG_TOP_K with the winner.

    K is where hit rate plateaus before noise/cost dominates.
    """
    import asyncio

    k_values = [1, 2, 3, 4, 5, 7, 10]
    results  = {}

    for k in k_values:
        pipeline.top_k = k
        hit_count = 0
        mrr_sum   = 0.0

        for item in test_queries:
            rag_result = asyncio.run(pipeline.answer(item["query"]))
            expected   = item["expected_doc_id"]
            found_rank = 0

            for rank, doc_id in enumerate(rag_result.source_ids, 1):
                if doc_id.startswith(expected):
                    found_rank = rank
                    break

            if found_rank > 0:
                hit_count += 1
                mrr_sum   += 1.0 / found_rank

        avg_tokens = k * 300  # approx tokens per chunk

        results[k] = {
            "hit_rate":            hit_count / len(test_queries) if test_queries else 0,
            "mrr":                 mrr_sum   / len(test_queries) if test_queries else 0,
            "avg_tokens_to_llm":   avg_tokens,
            "estimated_cost_usd":  avg_tokens * 0.00000015,  # gpt-4o-mini input pricing
        }

    return results


# ── Helper functions ──────────────────────────────────────────────────────────

def _mean(values) -> float:
    lst = list(values)
    return sum(lst) / len(lst) if lst else 0.0


def _mrr(records: list[EvalRecord]) -> float:
    if not records:
        return 0.0
    total = sum(
        1.0 / r.retrieval_rank
        for r in records
        if r.retrieval_rank > 0
    )
    return total / len(records)


def _percentile(values: list, p: int) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    index = int(len(sorted_vals) * p / 100)
    return sorted_vals[min(index, len(sorted_vals) - 1)]


def _f1_per_class(records: list[EvalRecord]) -> dict:
    classes = set(r.true_intent for r in records)
    f1s = {}
    for cls in classes:
        tp = sum(1 for r in records if r.true_intent == cls and r.predicted_intent == cls)
        fp = sum(1 for r in records if r.true_intent != cls and r.predicted_intent == cls)
        fn = sum(1 for r in records if r.true_intent == cls and r.predicted_intent != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s[cls]  = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
    return f1s


def _escalation_precision(records: list[EvalRecord]) -> float:
    escalated = [r for r in records if r.was_escalated]
    if not escalated:
        return 0.0
    correct = sum(1 for r in escalated if r.should_have_escalated)
    return correct / len(escalated)


def _escalation_recall(records: list[EvalRecord]) -> float:
    should_escalate = [r for r in records if r.should_have_escalated]
    if not should_escalate:
        return 0.0
    caught = sum(1 for r in should_escalate if r.was_escalated)
    return caught / len(should_escalate)


# ── Record persistence ────────────────────────────────────────────────────────

def save_records(records: list[EvalRecord], path: str):
    data = [r.__dict__ for r in records]
    Path(path).write_text(json.dumps(data, indent=2, default=str))


def load_records(path: str) -> list[EvalRecord]:
    data = json.loads(Path(path).read_text())
    return [EvalRecord(**d) for d in data]
