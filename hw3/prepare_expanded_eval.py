#!/usr/bin/env python3
"""Shuffle an expanded dataset and separate model inputs from its answer key."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


LABELS = {
    "high_real": "real",
    "low_real": "real",
    "altered": "fabricated",
    "novel": "fabricated",
}


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Explicitly use provisional labels.")
    args = parser.parse_args()
    with args.dataset.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if Counter(row["category"] for row in rows) != dict.fromkeys(LABELS, 100):
        parser.error("Expected 100 items in each of the four categories.")
    if len({row["item_id"] for row in rows}) != 400:
        parser.error("Expected 400 unique item IDs.")
    texts = {" ".join(row["text"].casefold().split()) for row in rows}
    if "" in texts or len(texts) != 400:
        parser.error("Expected 400 unique nonempty texts.")
    label_field = "provisional_label" if args.pilot else "gold_label"
    if any(row.get(label_field) != LABELS[row["category"]] for row in rows):
        parser.error(f"Each row needs a {label_field} consistent with its category.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mode = "pilot" if args.pilot else "expanded"
    inputs = args.output_dir / f"{mode}_model_inputs_seed42.csv"
    key = args.output_dir / f"{mode}_answer_key_seed42.csv"
    if inputs.exists() or key.exists():
        parser.error("Output files already exist. Choose a new output directory.")

    random.Random(42).shuffle(rows)
    numbered = [(f"E{index:03}", row) for index, row in enumerate(rows, 1)]
    write_csv(inputs, ["eval_id", "text"], (
        {"eval_id": item_id, "text": row["text"]} for item_id, row in numbered
    ))
    write_csv(key, ["eval_id", "item_id", "category", label_field, "cohort"], (
        {"eval_id": eval_id, **{field: row[field] for field in
                               ("item_id", "category", label_field, "cohort")}}
        for eval_id, row in numbered
    ))
    print(f"Prepared {len(rows)} {mode} inputs at {inputs} and answer key at {key}")


if __name__ == "__main__":
    main()
