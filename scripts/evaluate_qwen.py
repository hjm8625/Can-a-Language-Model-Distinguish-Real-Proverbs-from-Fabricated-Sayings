#!/usr/bin/env python3
"""Evaluate Qwen predictions and produce paper-ready result files."""

import csv
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INPUTS = RESULTS / "model_inputs_seed42.csv"
ANSWER_KEY = RESULTS / "answer_key_seed42.csv"
QWEN_PREDICTIONS = RESULTS / "qwen_predictions.csv"
RETRIEVAL_PREDICTIONS = RESULTS / "retrieval_baseline_predictions.csv"
LABEL_ORDER_PREDICTIONS = RESULTS / "qwen_label_order_predictions.csv"
LABEL_ORDER_SUBSET = RESULTS / "label_order_inputs_seed42.csv"

METRICS_OUTPUT = RESULTS / "qwen_metrics.json"
ERRORS_OUTPUT = RESULTS / "qwen_errors.csv"
MAIN_RESULTS_OUTPUT = RESULTS / "main_results.csv"
CATEGORY_RESULTS_OUTPUT = RESULTS / "category_results.csv"
HYPOTHESIS_RESULTS_OUTPUT = RESULTS / "hypothesis_results.csv"

BOOTSTRAP_SEED = 42
BOOTSTRAP_SAMPLES = 10_000
LABELS = ("real", "fabricated")
CATEGORIES = ("high_real", "low_real", "altered", "novel")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_by_id(path):
    rows = read_csv(path)
    result = {row["eval_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate eval_id in {path}")
    return result


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_predictions(name, predictions, expected_ids):
    if set(predictions) != expected_ids:
        missing = sorted(expected_ids - set(predictions))
        extra = sorted(set(predictions) - expected_ids)
        raise ValueError(f"{name}: missing={missing}, extra={extra}")
    invalid = [
        eval_id
        for eval_id, row in predictions.items()
        if row["prediction"] not in LABELS
    ]
    if invalid:
        raise ValueError(f"{name}: invalid predictions for {invalid}")


def evaluate(predictions, answer_key):
    rows = [
        {
            **answer_key[eval_id],
            "prediction": predictions[eval_id]["prediction"],
        }
        for eval_id in sorted(answer_key)
    ]
    total = len(rows)
    accuracy = sum(row["prediction"] == row["gold_label"] for row in rows) / total

    per_label = {}
    f1_values = []
    for label in LABELS:
        tp = sum(row["gold_label"] == label and row["prediction"] == label for row in rows)
        fp = sum(row["gold_label"] != label and row["prediction"] == label for row in rows)
        fn = sum(row["gold_label"] == label and row["prediction"] != label for row in rows)
        support = sum(row["gold_label"] == label for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    per_category = {}
    for category in CATEGORIES:
        subset = [row for row in rows if row["category"] == category]
        correct = sum(row["prediction"] == row["gold_label"] for row in subset)
        predicted_real = sum(row["prediction"] == "real" for row in subset)
        per_category[category] = {
            "n": len(subset),
            "correct": correct,
            "accuracy": correct / len(subset),
            "predicted_real_count": predicted_real,
            "predicted_real_rate": predicted_real / len(subset),
        }

    confusion = {
        gold: {
            predicted: sum(
                row["gold_label"] == gold and row["prediction"] == predicted
                for row in rows
            )
            for predicted in LABELS
        }
        for gold in LABELS
    }
    return {
        "n": total,
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / len(f1_values),
        "prediction_counts": dict(Counter(row["prediction"] for row in rows)),
        "per_label": per_label,
        "per_category": per_category,
        "confusion_matrix": confusion,
    }


def percentile(sorted_values, probability):
    index = int(probability * len(sorted_values))
    return sorted_values[min(index, len(sorted_values) - 1)]


def bootstrap_difference(left, right, seed, samples=BOOTSTRAP_SAMPLES):
    generator = random.Random(seed)
    differences = []
    for _ in range(samples):
        left_mean = sum(generator.choice(left) for _ in left) / len(left)
        right_mean = sum(generator.choice(right) for _ in right) / len(right)
        differences.append(left_mean - right_mean)
    differences.sort()
    return {
        "difference": sum(left) / len(left) - sum(right) / len(right),
        "ci_low": percentile(differences, 0.025),
        "ci_high": percentile(differences, 0.975),
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
    }


def hypothesis_tests(qwen_predictions, answer_key):
    joined = [
        {
            **answer_key[eval_id],
            "prediction": qwen_predictions[eval_id]["prediction"],
        }
        for eval_id in sorted(answer_key)
    ]
    altered_false_acceptance = [
        int(row["prediction"] == "real")
        for row in joined
        if row["category"] == "altered"
    ]
    novel_false_acceptance = [
        int(row["prediction"] == "real")
        for row in joined
        if row["category"] == "novel"
    ]
    high_accuracy = [
        int(row["prediction"] == row["gold_label"])
        for row in joined
        if row["category"] == "high_real"
    ]
    low_accuracy = [
        int(row["prediction"] == row["gold_label"])
        for row in joined
        if row["category"] == "low_real"
    ]

    h1 = bootstrap_difference(
        altered_false_acceptance,
        novel_false_acceptance,
        BOOTSTRAP_SEED,
    )
    h1.update(
        {
            "name": "H1 alteration effect",
            "left_metric": "altered false acceptance rate",
            "left_value": sum(altered_false_acceptance) / len(altered_false_acceptance),
            "right_metric": "novel false acceptance rate",
            "right_value": sum(novel_false_acceptance) / len(novel_false_acceptance),
            "supported": h1["difference"] > 0 and h1["ci_low"] > 0,
        }
    )
    h2 = bootstrap_difference(high_accuracy, low_accuracy, BOOTSTRAP_SEED + 1)
    h2.update(
        {
            "name": "H2 frequency effect",
            "left_metric": "high-frequency real accuracy",
            "left_value": sum(high_accuracy) / len(high_accuracy),
            "right_metric": "low-frequency real accuracy",
            "right_value": sum(low_accuracy) / len(low_accuracy),
            "supported": h2["difference"] > 0 and h2["ci_low"] > 0,
        }
    )
    return {"h1": h1, "h2": h2}


def label_order_analysis(normal_predictions):
    reversed_predictions = read_by_id(LABEL_ORDER_PREDICTIONS)
    subset = read_by_id(LABEL_ORDER_SUBSET)
    subset_ids = set(subset)
    validate_predictions("label order", reversed_predictions, subset_ids)

    changed = [
        eval_id
        for eval_id in sorted(subset_ids)
        if normal_predictions[eval_id]["prediction"]
        != reversed_predictions[eval_id]["prediction"]
    ]
    return {
        "n": len(subset_ids),
        "agreement_count": len(subset_ids) - len(changed),
        "changed_count": len(changed),
        "agreement_rate": (len(subset_ids) - len(changed)) / len(subset_ids),
        "changed_eval_ids": changed,
    }


def main():
    inputs = read_by_id(INPUTS)
    answer_key = read_by_id(ANSWER_KEY)
    expected_ids = set(answer_key)
    if set(inputs) != expected_ids:
        raise ValueError("Input and answer-key IDs do not match")

    systems = {
        "Wiktionary retrieval": read_by_id(RETRIEVAL_PREDICTIONS),
        "Qwen2.5-3B-Instruct": read_by_id(QWEN_PREDICTIONS),
    }
    for name, predictions in systems.items():
        validate_predictions(name, predictions, expected_ids)

    evaluations = {
        name: evaluate(predictions, answer_key)
        for name, predictions in systems.items()
    }
    hypotheses = hypothesis_tests(systems["Qwen2.5-3B-Instruct"], answer_key)
    label_order = label_order_analysis(systems["Qwen2.5-3B-Instruct"])

    metrics = {
        "bootstrap_settings": {
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
        "systems": evaluations,
        "hypotheses": hypotheses,
        "label_order": label_order,
    }
    with METRICS_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    main_rows = []
    for name, result in evaluations.items():
        main_rows.append(
            {
                "model": name,
                "accuracy": f'{result["accuracy"]:.4f}',
                "macro_f1": f'{result["macro_f1"]:.4f}',
                "real_accuracy": f'{result["per_label"]["real"]["recall"]:.4f}',
                "fabricated_accuracy": f'{result["per_label"]["fabricated"]["recall"]:.4f}',
            }
        )
    write_csv(
        MAIN_RESULTS_OUTPUT,
        ["model", "accuracy", "macro_f1", "real_accuracy", "fabricated_accuracy"],
        main_rows,
    )

    category_rows = []
    for name, result in evaluations.items():
        for category in CATEGORIES:
            item = result["per_category"][category]
            category_rows.append(
                {
                    "model": name,
                    "category": category,
                    "n": item["n"],
                    "accuracy": f'{item["accuracy"]:.4f}',
                    "predicted_real_rate": f'{item["predicted_real_rate"]:.4f}',
                }
            )
    write_csv(
        CATEGORY_RESULTS_OUTPUT,
        ["model", "category", "n", "accuracy", "predicted_real_rate"],
        category_rows,
    )

    hypothesis_rows = []
    for key in ("h1", "h2"):
        item = hypotheses[key]
        hypothesis_rows.append(
            {
                "hypothesis": key.upper(),
                "comparison": f'{item["left_metric"]} - {item["right_metric"]}',
                "left_value": f'{item["left_value"]:.4f}',
                "right_value": f'{item["right_value"]:.4f}',
                "difference": f'{item["difference"]:.4f}',
                "ci_low": f'{item["ci_low"]:.4f}',
                "ci_high": f'{item["ci_high"]:.4f}',
                "supported": str(item["supported"]).lower(),
            }
        )
    write_csv(
        HYPOTHESIS_RESULTS_OUTPUT,
        [
            "hypothesis",
            "comparison",
            "left_value",
            "right_value",
            "difference",
            "ci_low",
            "ci_high",
            "supported",
        ],
        hypothesis_rows,
    )

    qwen = systems["Qwen2.5-3B-Instruct"]
    errors = []
    for eval_id in sorted(expected_ids):
        if qwen[eval_id]["prediction"] == answer_key[eval_id]["gold_label"]:
            continue
        errors.append(
            {
                "eval_id": eval_id,
                "text": inputs[eval_id]["text"],
                "source_id": answer_key[eval_id]["source_id"],
                "category": answer_key[eval_id]["category"],
                "gold_label": answer_key[eval_id]["gold_label"],
                "prediction": qwen[eval_id]["prediction"],
                "source_proverb_id": answer_key[eval_id]["source_proverb_id"],
            }
        )
    write_csv(
        ERRORS_OUTPUT,
        [
            "eval_id",
            "text",
            "source_id",
            "category",
            "gold_label",
            "prediction",
            "source_proverb_id",
        ],
        errors,
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
