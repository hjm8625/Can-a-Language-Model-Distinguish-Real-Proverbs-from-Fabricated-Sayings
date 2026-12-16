#!/usr/bin/env python3
"""Evaluate the frozen HW2 Wiktionary retrieval baseline on final HW3 inputs."""

import hashlib
import json
import sys
from pathlib import Path


HW3 = Path(__file__).resolve().parent
HW2 = HW3.parent
sys.path.insert(0, str(HW2 / "scripts"))
from evaluate_qwen import evaluate, hypothesis_tests, read_by_id
from run_baselines import SIMILARITY_THRESHOLD, read_csv, retrieval_predictions, write_csv


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    folder = HW3 / "final_eval"
    input_path = folder / "expanded_model_inputs_seed42.csv"
    key = read_by_id(folder / "expanded_answer_key_seed42.csv")
    inputs = read_by_id(input_path)
    if len(inputs) != 400 or inputs.keys() != key.keys():
        raise ValueError("Expected 400 matching final inputs and answer-key IDs.")

    reference_path = HW2 / "wiktionary_proverbs_reference.csv"
    references = [row["proverb"] for row in read_csv(reference_path)]
    if len(references) != 1598 or len(set(references)) != len(references):
        raise ValueError("Expected the frozen 1,598-entry HW2 reference list.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "retrieval_baseline_predictions.csv"
    metrics_path = args.output_dir / "retrieval_baseline_metrics.json"
    if output_path.exists() or metrics_path.exists():
        raise FileExistsError("The final retrieval outputs already exist.")

    rows = retrieval_predictions(list(inputs.values()), references)
    predictions = {row["eval_id"]: row for row in rows}
    metrics = evaluate(predictions, key)
    positives = [float(row["max_similarity"]) for row in rows
                 if key[row["eval_id"]]["gold_label"] == "real"]
    negatives = [float(row["max_similarity"]) for row in rows
                 if key[row["eval_id"]]["gold_label"] == "fabricated"]
    wins = sum(pos > neg for pos in positives for neg in negatives)
    ties = sum(pos == neg for pos in positives for neg in negatives)

    metrics.update(
        auroc=(wins + 0.5 * ties) / (len(positives) * len(negatives)),
        hypotheses=hypothesis_tests(predictions, key),
        settings={
            "reference_size": len(references),
            "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "similarity": "Jaccard over character 3–5 grams",
            "threshold": SIMILARITY_THRESHOLD,
        },
    )
    write_csv(output_path, list(rows[0]), rows)
    metrics["settings"]["output_sha256"] = hashlib.sha256(output_path.read_bytes()).hexdigest()
    with metrics_path.open("x", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    print(f'{metrics["accuracy"]:.1%} accuracy, {metrics["macro_f1"]:.3f} macro-F1, '
          f'{metrics["auroc"]:.4f} AUROC.')


if __name__ == "__main__":
    main()
