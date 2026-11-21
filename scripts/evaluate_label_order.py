#!/usr/bin/env python3
"""Compare normal and reversed-label predictions on the fixed subset."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
NORMAL = RESULTS / "qwen_predictions.csv"
REVERSED = RESULTS / "qwen_label_order_predictions.csv"
SUBSET = RESULTS / "label_order_inputs_seed42.csv"
OUTPUT = RESULTS / "label_order_results.json"
CHANGED = RESULTS / "label_order_changed_items.csv"


def read_by_id(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["eval_id"]: row for row in csv.DictReader(file)}


def main():
    normal = read_by_id(NORMAL)
    reversed_predictions = read_by_id(REVERSED)
    subset = read_by_id(SUBSET)
    subset_ids = set(subset)

    if len(subset_ids) != 40:
        raise ValueError(f"Expected 40 subset items, found {len(subset_ids)}")
    if not subset_ids <= normal.keys() or not subset_ids <= reversed_predictions.keys():
        raise ValueError("Both prediction files must contain every subset ID")

    changed = []
    invalid = 0
    for eval_id in sorted(subset_ids):
        normal_label = normal[eval_id]["prediction"]
        reversed_label = reversed_predictions[eval_id]["prediction"]
        if "invalid" in {normal_label, reversed_label}:
            invalid += 1
        if normal_label != reversed_label:
            changed.append(
                {
                    "eval_id": eval_id,
                    "text": subset[eval_id]["text"],
                    "normal_prediction": normal_label,
                    "reversed_prediction": reversed_label,
                }
            )

    with CHANGED.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "eval_id",
                "text",
                "normal_prediction",
                "reversed_prediction",
            ],
        )
        writer.writeheader()
        writer.writerows(changed)

    results = {
        "sample_size": len(subset_ids),
        "changed_predictions": len(changed),
        "agreement_count": len(subset_ids) - len(changed),
        "agreement_rate": (len(subset_ids) - len(changed)) / len(subset_ids),
        "invalid_outputs": invalid,
    }
    with OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
