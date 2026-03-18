from __future__ import annotations

import re
import string
from collections import defaultdict
from typing import Any


def normalize_answer(text: str) -> str:
    text = text.strip().lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["method"]].append(record)

    summary: dict[str, Any] = {}
    for method, items in grouped.items():
        scores = [float(item["score"]) for item in items]
        accepted = [
            float(item.get("aux", {}).get("probe_gate", {}).get("accepted", False))
            for item in items
            if "probe_gate" in item.get("aux", {})
        ]
        summary[method] = {
            "count": len(items),
            "mean_score": sum(scores) / max(len(scores), 1),
            "accept_rate": sum(accepted) / max(len(accepted), 1) if accepted else None,
        }
    return summary


def negative_transfer_rate(
    records: list[dict[str, Any]],
    base_method: str = "NoComm",
    target_method: str = "LatentComm",
) -> float | None:
    by_sample: dict[str, dict[str, float]] = defaultdict(dict)
    for record in records:
        by_sample[record["sample_id"]][record["method"]] = float(record["score"])

    comparable = [
        sample_scores
        for sample_scores in by_sample.values()
        if base_method in sample_scores and target_method in sample_scores
    ]
    if not comparable:
        return None

    regressions = sum(
        1 for sample_scores in comparable if sample_scores[target_method] < sample_scores[base_method]
    )
    return regressions / len(comparable)
