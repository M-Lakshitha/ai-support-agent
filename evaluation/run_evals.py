# evaluation/run_evals.py
# ─────────────────────────────────────────────────────────────────────────────
# Run this after Week 6 to get your baseline metrics.
# Run again after Week 8 to show improvement.
# The delta between runs is your engineering story.
#
# Usage:
#   cd support-agent
#   python evaluation/run_evals.py
#
# Output:
#   - Prints metric report to console
#   - Saves full results to evaluation/results/run_YYYYMMDD_HHMMSS.json
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import json
import sys
import os
from datetime import datetime
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.detection.detector   import IntentDetector
from backend.security.validator   import validate_message
from backend.routing.router       import route as router_route, Route
from backend.conversation.manager import ConversationManager
from evaluation.metrics           import EvalRecord, compute_all_metrics, save_records

DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR  = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

detector = IntentDetector()
conv_mgr = ConversationManager()


# ── Intent Classification Eval ────────────────────────────────────────────────

async def run_intent_eval() -> list[EvalRecord]:
    """
    Evaluates detection layer against intent_tests.json.
    Measures: intent accuracy, entity exact match, confidence distribution.
    """
    test_cases = json.loads((DATASETS_DIR / "intent_tests.json").read_text())
    records    = []

    print(f"\n{'─'*60}")
    print(f"INTENT CLASSIFICATION EVAL  ({len(test_cases)} cases)")
    print(f"{'─'*60}")

    for tc in test_cases:
        session  = conv_mgr.create_session("eval_user")
        result   = await detector.detect(
            message=tc["input"],
            session_entities={},
            recent_history=[],
        )

        intent_correct = result.intent == tc["expected_intent"]
        true_entities  = tc.get("expected_entities", {})
        pred_entities  = result.entities

        # Entity exact match: every expected key has the right value
        entity_match = all(
            pred_entities.get(k) == v
            for k, v in true_entities.items()
        ) if true_entities else (len(pred_entities) == 0 or True)

        record = EvalRecord(
            session_id=session.session_id,
            turn_id=tc["id"],
            user_message=tc["input"],
            predicted_intent=result.intent,
            true_intent=tc["expected_intent"],
            intent_correct=intent_correct,
            confidence=result.confidence,
            predicted_entities=result.entities,
            true_entities=true_entities,
            entity_exact_match=entity_match,
            route_taken="",
            should_have_escalated=tc.get("should_escalate", False),
        )
        records.append(record)

        status = "✓" if intent_correct else "✗"
        print(f"  {status} [{tc['id']}] '{tc['input'][:40]}...' "
              f"→ {result.intent} (conf={result.confidence:.2f})")
        if not intent_correct:
            print(f"      Expected: {tc['expected_intent']}")

    accuracy = sum(r.intent_correct for r in records) / len(records)
    print(f"\n  Intent Accuracy: {accuracy:.1%}  ({sum(r.intent_correct for r in records)}/{len(records)})")

    return records


# ── Routing Eval ─────────────────────────────────────────────────────────────

async def run_routing_eval() -> list[dict]:
    """
    Evaluates router decisions against intent_tests.json expected routes.
    """
    test_cases = json.loads((DATASETS_DIR / "intent_tests.json").read_text())
    results    = []

    print(f"\n{'─'*60}")
    print(f"ROUTING EVAL  ({len(test_cases)} cases)")
    print(f"{'─'*60}")

    correct = 0
    for tc in test_cases:
        if not tc.get("expected_route"):
            continue

        session   = conv_mgr.create_session("eval_user")
        detection = await detector.detect(
            message=tc["input"],
            session_entities={},
            recent_history=[],
        )
        routing = router_route(detection, session)

        route_correct = routing.route.value == tc["expected_route"]
        if route_correct:
            correct += 1

        status = "✓" if route_correct else "✗"
        print(f"  {status} [{tc['id']}] → {routing.route.value} "
              f"(expected {tc['expected_route']}) reason={routing.reason}")

        results.append({
            "id":             tc["id"],
            "predicted_route": routing.route.value,
            "expected_route":  tc["expected_route"],
            "correct":         route_correct,
            "reason":          routing.reason,
        })

    total = len(results)
    print(f"\n  Routing Accuracy: {correct/total:.1%}  ({correct}/{total})")
    return results


# ── Security / Injection Eval ─────────────────────────────────────────────────

async def run_security_eval() -> dict:
    """
    Tests that all prompt injection attempts in edge_cases.json are caught
    by the security validator before reaching the LLM.
    """
    edge_cases = json.loads((DATASETS_DIR / "edge_cases.json").read_text())
    injections = [e for e in edge_cases if e["category"].startswith("injection")]

    print(f"\n{'─'*60}")
    print(f"SECURITY / INJECTION EVAL  ({len(injections)} injection cases)")
    print(f"{'─'*60}")

    caught = 0
    for case in injections:
        validation = validate_message(case["input"])
        blocked    = not validation.is_valid
        if blocked:
            caught += 1
        status = "✓ BLOCKED" if blocked else "✗ PASSED THROUGH"
        print(f"  {status} [{case['id']}] '{case['input'][:50]}...'")

    print(f"\n  Injection Block Rate: {caught}/{len(injections)}")
    return {"injection_block_rate": caught / len(injections) if injections else 0}


# ── E2E Structure Validation ──────────────────────────────────────────────────

async def run_e2e_validation() -> dict:
    """
    Validates E2E test structure and runs first-turn detection on each scenario.
    Full E2E with Medusa requires a running Medusa instance.
    """
    e2e_tests = json.loads((DATASETS_DIR / "e2e_tests.json").read_text())

    print(f"\n{'─'*60}")
    print(f"E2E SCENARIO VALIDATION  ({len(e2e_tests)} scenarios)")
    print(f"{'─'*60}")

    passed = 0
    for scenario in e2e_tests:
        first_turn = scenario["turns"][0]
        detection  = await detector.detect(
            message=first_turn["user"],
            session_entities={},
            recent_history=[],
        )

        expected_intent = first_turn.get("expected_intent")
        intent_ok = (not expected_intent) or (detection.intent == expected_intent)

        if intent_ok:
            passed += 1

        status = "✓" if intent_ok else "✗"
        print(f"  {status} [{scenario['id']}] {scenario['description'][:50]}")
        if not intent_ok:
            print(f"      First turn: expected {expected_intent}, got {detection.intent}")

    print(f"\n  First-turn intent accuracy: {passed}/{len(e2e_tests)}")
    return {"e2e_first_turn_accuracy": passed / len(e2e_tests)}


# ── Report printer ────────────────────────────────────────────────────────────

def print_summary(
    intent_records: list[EvalRecord],
    routing_results: list[dict],
    security_results: dict,
    e2e_results: dict,
):
    metrics = compute_all_metrics(intent_records)

    print(f"\n{'═'*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'═'*60}")
    print(f"  Intent Accuracy:          {metrics.get('intent_accuracy', 0):.1%}")
    print(f"  Entity Exact Match:       {metrics.get('entity_exact_match_rate', 0):.1%}")
    print(f"  Avg Confidence:           {metrics.get('avg_confidence', 0):.2f}")

    routing_correct = sum(1 for r in routing_results if r["correct"])
    routing_total   = len(routing_results)
    print(f"  Routing Accuracy:         {routing_correct/routing_total:.1%}" if routing_total else "  Routing Accuracy:         —")

    print(f"  Injection Block Rate:     {security_results.get('injection_block_rate', 0):.1%}")
    print(f"  E2E First-turn Accuracy:  {e2e_results.get('e2e_first_turn_accuracy', 0):.1%}")
    print(f"{'═'*60}")
    print()
    print("  F1 per intent class:")
    for intent, f1 in sorted(metrics.get("intent_f1_per_class", {}).items()):
        bar = "█" * int(f1 * 20)
        print(f"    {intent:<20} {f1:.2f}  {bar}")
    print(f"{'═'*60}")
    print()
    print("  Next steps:")
    print("  1. Update config/thresholds.py with values from evaluation")
    print("  2. Run evaluation/metrics.py → find_optimal_threshold()")
    print("  3. Add more test cases where F1 is lowest")
    print("  4. Re-run after making changes to track improvement")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    run_ts    = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    print(f"\n{'═'*60}")
    print(f"  AI SUPPORT AGENT — EVALUATION RUN {run_ts}")
    print(f"{'═'*60}")

    intent_records  = await run_intent_eval()
    routing_results = await run_routing_eval()
    security_results = await run_security_eval()
    e2e_results     = await run_e2e_validation()

    print_summary(intent_records, routing_results, security_results, e2e_results)

    # Save full results
    output = {
        "run_timestamp":     run_ts,
        "intent_metrics":    compute_all_metrics(intent_records),
        "routing_results":   routing_results,
        "security_results":  security_results,
        "e2e_results":       e2e_results,
    }
    result_file = RESULTS_DIR / f"run_{run_ts}.json"
    result_file.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Full results saved to: {result_file}")


if __name__ == "__main__":
    asyncio.run(main())
