#!/usr/bin/env python3
"""Create shuffled model inputs and a separate answer key."""

import csv
import random
from pathlib import Path


SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SOURCE = ROOT / "final_dataset_200.csv"
MODEL_INPUTS = RESULTS / "model_inputs_seed42.csv"
ANSWER_KEY = RESULTS / "answer_key_seed42.csv"


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    with SOURCE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 200:
        raise ValueError(f"Expected 200 rows, found {len(rows)}")
    if len({row["id"] for row in rows}) != 200:
        raise ValueError("Source IDs must be unique")

    random.Random(SEED).shuffle(rows)

    model_rows = []
    answer_rows = []
    for index, row in enumerate(rows, start=1):
        eval_id = f"E{index:03d}"
        model_rows.append({"eval_id": eval_id, "text": row["text"]})
        answer_rows.append(
            {
                "eval_id": eval_id,
                "source_id": row["id"],
                "gold_label": row["gold_label"],
                "category": row["category"],
                "source_proverb_id": row["source_id"],
            }
        )

    write_csv(MODEL_INPUTS, ["eval_id", "text"], model_rows)
    write_csv(
        ANSWER_KEY,
        ["eval_id", "source_id", "gold_label", "category", "source_proverb_id"],
        answer_rows,
    )


if __name__ == "__main__":
    main()
