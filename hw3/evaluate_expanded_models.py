#!/usr/bin/env python3
"""Score expanded model predictions locally against the matching answer key."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from prepare_expanded_eval import LABELS
from run_expanded_model import MODELS


HW2_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(HW2_SCRIPTS))
from evaluate_qwen import bootstrap_difference, evaluate, hypothesis_tests, read_by_id


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_run(model, input_path, prediction_path, metadata_path, expected_ids):
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "model_id": MODELS[model],
        "input_sha256": sha256(input_path),
        "output_sha256": sha256(prediction_path),
        "num_predictions": len(expected_ids),
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"{model}: metadata mismatch for {field}.")
    predictions = read_by_id(prediction_path)
    if predictions.keys() != expected_ids:
        raise ValueError(f"{model}: prediction IDs differ from the input IDs.")
    if any(row["prediction"] not in ("real", "fabricated", "invalid")
           for row in predictions.values()):
        raise ValueError(f"{model}: unexpected prediction label.")
    return predictions


def alternative_h2(frequency_path, answer_key, inputs, predictions):
    with frequency_path.open(encoding="utf-8-sig", newline="") as file:
        frequencies = list(csv.DictReader(file))
    counts = {row["item_id"]: row for row in frequencies}
    real_rows = [row for row in answer_key.values() if row["gold_label"] == "real"]
    if len(counts) != len(frequencies) or set(counts) != {row["item_id"] for row in real_rows}:
        raise ValueError("OANC counts must cover exactly the 200 real item IDs.")
    for row in real_rows:
        if counts[row["item_id"]]["text"] != inputs[row["eval_id"]]["text"]:
            raise ValueError(f'OANC expression does not match input: {row["item_id"]}')
    ranked = sorted(real_rows, key=lambda row: (
        -int(counts[row["item_id"]]["oanc_document_count"]), row["item_id"]
    ))
    high, low = [
        [int(predictions[row["eval_id"]]["prediction"] == "real") for row in group]
        for group in (ranked[:100], ranked[100:])
    ]
    result = bootstrap_difference(high, low, seed=43)
    result.update(
        high_accuracy=sum(high) / len(high),
        low_accuracy=sum(low) / len(low),
        supported=result["difference"] > 0 and result["ci_low"] > 0,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--answer-key", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--oanc-counts", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    inputs = read_by_id(args.inputs)
    key = read_by_id(args.answer_key)
    if len(inputs) != 400 or inputs.keys() != key.keys():
        parser.error("Expected 400 matching input and answer-key IDs.")
    if Counter(row["category"] for row in key.values()) != dict.fromkeys(LABELS, 100):
        parser.error("Expected 100 items per answer-key category.")
    label_field = "provisional_label" if args.pilot else "gold_label"
    for row in key.values():
        if row.get(label_field) != LABELS[row["category"]]:
            parser.error(f"Expected {label_field} to match its category.")
        row["gold_label"] = row[label_field]

    results = {}
    for model in args.models:
        predictions = validate_run(
            model, args.inputs, args.results_dir / f"{model}_predictions.csv",
            args.results_dir / f"{model}_metadata.json", set(inputs),
        )
        metrics = evaluate(predictions, key)
        metrics["invalid_count"] = metrics["prediction_counts"].get("invalid", 0)
        metrics["hypotheses"] = hypothesis_tests(predictions, key)
        if args.oanc_counts:
            metrics["h2_oanc"] = alternative_h2(args.oanc_counts, key, inputs, predictions)
        results[model] = metrics

    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"evaluation": "pilot" if args.pilot else "final", "models": results}, file, indent=2)
    for model, metrics in results.items():
        print(f'{model}: accuracy {metrics["accuracy"]:.1%}, '
              f'macro-F1 {metrics["macro_f1"]:.3f}, invalid {metrics["invalid_count"]}')


if __name__ == "__main__":
    main()
