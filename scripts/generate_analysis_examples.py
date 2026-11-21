#!/usr/bin/env python3
"""Generate reproducible qualitative-analysis samples."""

import csv
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEED = 42
CATEGORIES = ("high_real", "low_real", "altered", "novel")
SAMPLES_PER_OUTCOME = 2


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_by_id(path):
    return {row["eval_id"]: row for row in read_csv(path)}


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    inputs = read_by_id(RESULTS / "model_inputs_seed42.csv")
    answer_key = read_by_id(RESULTS / "answer_key_seed42.csv")
    qwen = read_by_id(RESULTS / "qwen_predictions.csv")
    retrieval = read_by_id(RESULTS / "retrieval_baseline_predictions.csv")
    final_data = {row["id"]: row for row in read_csv(ROOT / "final_dataset_200.csv")}

    joined = []
    for eval_id in sorted(answer_key):
        key = answer_key[eval_id]
        source_id = key["source_id"]
        source_proverb_id = key["source_proverb_id"]
        joined.append(
            {
                "eval_id": eval_id,
                "text": inputs[eval_id]["text"],
                "source_id": source_id,
                "category": key["category"],
                "gold_label": key["gold_label"],
                "qwen_prediction": qwen[eval_id]["prediction"],
                "retrieval_prediction": retrieval[eval_id]["prediction"],
                "qwen_correct": qwen[eval_id]["prediction"] == key["gold_label"],
                "retrieval_correct": retrieval[eval_id]["prediction"]
                == key["gold_label"],
                "source_proverb_id": source_proverb_id,
                "source_proverb_text": (
                    final_data[source_proverb_id]["text"] if source_proverb_id else ""
                ),
                "retrieval_similarity": retrieval[eval_id]["max_similarity"],
                "nearest_wiktionary_proverb": retrieval[eval_id][
                    "nearest_wiktionary_proverb"
                ],
            }
        )

    generator = random.Random(SEED)
    sampled = []
    for category in CATEGORIES:
        for outcome, expected in (("success", True), ("failure", False)):
            candidates = [
                row
                for row in joined
                if row["category"] == category and row["qwen_correct"] is expected
            ]
            chosen = generator.sample(candidates, SAMPLES_PER_OUTCOME)
            for row in chosen:
                sampled.append({"sample_type": outcome, **row})

    sample_fields = [
        "sample_type",
        "eval_id",
        "text",
        "source_id",
        "category",
        "gold_label",
        "qwen_prediction",
        "retrieval_prediction",
        "qwen_correct",
        "retrieval_correct",
        "source_proverb_id",
        "source_proverb_text",
        "retrieval_similarity",
        "nearest_wiktionary_proverb",
    ]
    write_csv(RESULTS / "sampled_examples.csv", sample_fields, sampled)

    disagreements = [
        row for row in joined if row["qwen_prediction"] != row["retrieval_prediction"]
    ]
    write_csv(
        RESULTS / "model_disagreements.csv",
        sample_fields[1:],
        disagreements,
    )

    summary = []
    for category in CATEGORIES:
        subset = [row for row in joined if row["category"] == category]
        errors = [row for row in subset if not row["qwen_correct"]]
        disagreement_subset = [
            row
            for row in subset
            if row["qwen_prediction"] != row["retrieval_prediction"]
        ]
        summary.append(
            {
                "category": category,
                "n": len(subset),
                "qwen_errors": len(errors),
                "qwen_error_rate": f"{len(errors) / len(subset):.4f}",
                "model_disagreements": len(disagreement_subset),
                "disagreement_rate": f"{len(disagreement_subset) / len(subset):.4f}",
            }
        )
    write_csv(
        RESULTS / "analysis_summary.csv",
        [
            "category",
            "n",
            "qwen_errors",
            "qwen_error_rate",
            "model_disagreements",
            "disagreement_rate",
        ],
        summary,
    )

    print("Sampled examples:", len(sampled))
    print("Qwen/retrieval disagreements:", len(disagreements))
    print("Disagreement categories:", Counter(row["category"] for row in disagreements))


if __name__ == "__main__":
    main()
