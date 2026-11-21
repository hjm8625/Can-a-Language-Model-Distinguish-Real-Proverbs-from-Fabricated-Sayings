#!/usr/bin/env python3
"""Run the external-dictionary retrieval baseline."""

import csv
import json
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INPUTS = RESULTS / "model_inputs_seed42.csv"
ANSWER_KEY = RESULTS / "answer_key_seed42.csv"
REFERENCE = ROOT / "wiktionary_proverbs_reference.csv"
RETRIEVAL_OUTPUT = RESULTS / "retrieval_baseline_predictions.csv"
METRICS_OUTPUT = RESULTS / "baseline_metrics.json"

SIMILARITY_THRESHOLD = 0.80
USER_AGENT = "NLP-HW2-ProverbStudy/1.0 (educational research)"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def character_ngrams(text, minimum=3, maximum=5):
    normalized = f" {normalize(text)} "
    return {
        normalized[index : index + size]
        for size in range(minimum, maximum + 1)
        for index in range(len(normalized) - size + 1)
    }


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def fetch_wiktionary_reference():
    endpoint = "https://en.wiktionary.org/w/api.php"
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": "Category:English proverbs",
        "cmnamespace": "0",
        "cmlimit": "500",
        "format": "json",
    }
    rows = []
    continuation = None

    while True:
        query = dict(params)
        if continuation:
            query["cmcontinue"] = continuation
        url = endpoint + "?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
        rows.extend(item["title"] for item in payload["query"]["categorymembers"])
        continuation = payload.get("continue", {}).get("cmcontinue")
        if not continuation:
            break

    unique_rows = sorted(set(rows), key=str.casefold)
    write_csv(
        REFERENCE,
        ["proverb", "source", "retrieved_date"],
        [
            {
                "proverb": proverb,
                "source": "https://en.wiktionary.org/wiki/Category:English_proverbs",
                "retrieved_date": "2026-11-16",
            }
            for proverb in unique_rows
        ],
    )
    return unique_rows


def load_or_fetch_wiktionary_reference():
    if REFERENCE.exists():
        return [row["proverb"] for row in read_csv(REFERENCE)]
    return fetch_wiktionary_reference()


def retrieval_predictions(inputs, references):
    reference_data = [
        (reference, character_ngrams(reference)) for reference in references
    ]
    predictions = []

    for row in inputs:
        query_ngrams = character_ngrams(row["text"])
        best_reference = ""
        best_score = -1.0
        for reference, reference_ngrams in reference_data:
            score = jaccard(query_ngrams, reference_ngrams)
            if score > best_score:
                best_reference = reference
                best_score = score
        predictions.append(
            {
                "eval_id": row["eval_id"],
                "prediction": (
                    "real" if best_score >= SIMILARITY_THRESHOLD else "fabricated"
                ),
                "max_similarity": f"{best_score:.6f}",
                "nearest_wiktionary_proverb": best_reference,
            }
        )
    return predictions


def classification_metrics(predictions, answer_key):
    gold = {row["eval_id"]: row for row in answer_key}
    pairs = [(gold[row["eval_id"]], row["prediction"]) for row in predictions]
    accuracy = sum(item[0]["gold_label"] == item[1] for item in pairs) / len(pairs)

    f1_scores = []
    for label in ("real", "fabricated"):
        true_positive = sum(g["gold_label"] == label and p == label for g, p in pairs)
        false_positive = sum(g["gold_label"] != label and p == label for g, p in pairs)
        false_negative = sum(g["gold_label"] == label and p != label for g, p in pairs)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        f1_scores.append(f1)

    category_accuracy = {}
    for category in sorted({item[0]["category"] for item in pairs}):
        category_pairs = [item for item in pairs if item[0]["category"] == category]
        category_accuracy[category] = sum(
            gold_row["gold_label"] == prediction
            for gold_row, prediction in category_pairs
        ) / len(category_pairs)

    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "category_accuracy": category_accuracy,
        "prediction_counts": dict(Counter(row["prediction"] for row in predictions)),
    }


def main():
    inputs = read_csv(INPUTS)
    answer_key = read_csv(ANSWER_KEY)
    references = load_or_fetch_wiktionary_reference()

    retrieval = retrieval_predictions(inputs, references)

    write_csv(
        RETRIEVAL_OUTPUT,
        [
            "eval_id",
            "prediction",
            "max_similarity",
            "nearest_wiktionary_proverb",
        ],
        retrieval,
    )

    results = {
        "settings": {
            "retrieval_reference": "Wiktionary Category:English proverbs",
            "reference_size": len(references),
            "similarity": "Jaccard similarity over character 3-5 grams",
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "threshold_selection": "fixed before evaluation",
        },
        "retrieval": classification_metrics(retrieval, answer_key),
    }
    with METRICS_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
