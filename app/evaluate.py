"""Evaluate the performance of the question answering system on a labelled evaluation set."""

import json

from app.config import DATA_DIR
from app.store import search
from app.qa import answer

EVAL_SET_PATH = DATA_DIR / "eval_set.json"
DECLINE_MARKERS = (
    "do not contain",
    "does not contain",
    "not included",
    "do not include",
    "unable to find",
    "cannot answer",
)


def load_eval_set() -> list[dict]:
    """Load the labelled evaluation questions."""
    with open(EVAL_SET_PATH) as f:
        return json.load(f)


def score_retrieval(case: dict, k: int = 5) -> dict:
    """Measure whether retrieval surfaced chunks containing the expected answer.

    Relevance is judged by substring containment rather than hand-labelling:
    a chunk is relevant if it contains the expected figure or keyword. This
    is only meaningful for cases with an expected value, so decline cases
    return None.
    """
    if case["expected"] is None:
        return {"hit": None, "precision": None}

    retrieved = search(case["question"], n=k)
    expected = case["expected"].lower()
    relevant = [r for r in retrieved if expected in r["text"].lower()]

    return {
        "hit": len(relevant) > 0,
        "precision": len(relevant) / len(retrieved) if retrieved else 0.0,
    }


def score_answer(case: dict) -> dict:
    """Check whether the answer contains the expected value, or declines."""
    response = answer(case["question"])
    lowered = response.lower()

    if case["should_answer"]:
        correct = case["expected"].lower() in lowered
    else:
        correct = any(marker in lowered for marker in DECLINE_MARKERS)

    return {"correct": correct, "response": response}


def run_evaluation() -> list[dict]:
    """Run retrieval and answer scoring on the labelled evaluation set."""
    eval_set = load_eval_set()
    results = []

    for case in eval_set:
        retrieval_score = score_retrieval(case)
        answer_score = score_answer(case)

        results.append(
            {
                "question": case["question"],
                "expected": case["expected"],
                "should_answer": case["should_answer"],
                "category": case["category"],
                **retrieval_score,
                **answer_score,
            }
        )

    return results