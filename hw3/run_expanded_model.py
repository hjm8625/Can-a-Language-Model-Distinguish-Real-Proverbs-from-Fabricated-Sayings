#!/usr/bin/env python3
"""Run one open-weight model on the expanded expression-classification task."""

import argparse
import csv
import sys
from pathlib import Path

from run_qwen_aligned import USER_PROMPT


MODELS = {
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results_expanded"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    with args.input.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["eval_id", "text"]:
            parser.error("Provide the model input CSV with eval_id,text columns.")
        rows = list(reader)
    if len(rows) != 400 or len({row["eval_id"] for row in rows}) != 400:
        parser.error("Expected 400 inputs with unique evaluation IDs.")
    if any(not row["eval_id"] or not row["text"] for row in rows):
        parser.error("Input IDs and texts must be nonempty.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.model}_predictions.csv"
    metadata = args.output_dir / f"{args.model}_metadata.json"
    if output.exists() or metadata.exists():
        parser.error("Results already exist for this model. Use a fresh --output-dir.")

    # Keep the submitted runner's parser, system message and generation settings.
    import run_qwen_colab

    run_qwen_colab.MODEL_ID = MODELS[args.model]
    run_qwen_colab.USER_PROMPT = USER_PROMPT
    sys.argv[1:] = [
        "--input", str(args.input),
        "--output", str(output),
        "--metadata", str(metadata),
        "--batch-size", str(args.batch_size),
    ]
    run_qwen_colab.main()


if __name__ == "__main__":
    main()
