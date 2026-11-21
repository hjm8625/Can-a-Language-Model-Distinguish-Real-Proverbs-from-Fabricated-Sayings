#!/usr/bin/env python3
"""Select a reproducible 20% subset for the label-order check."""

import csv
import random
from pathlib import Path


SEED = 42
SAMPLE_SIZE = 40
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SOURCE = RESULTS / "model_inputs_seed42.csv"
OUTPUT = RESULTS / "label_order_inputs_seed42.csv"


def main():
    with SOURCE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 200:
        raise ValueError(f"Expected 200 rows, found {len(rows)}")

    selected_ids = set(random.Random(SEED).sample(range(len(rows)), SAMPLE_SIZE))
    selected = [row for index, row in enumerate(rows) if index in selected_ids]

    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["eval_id", "text"])
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    main()
