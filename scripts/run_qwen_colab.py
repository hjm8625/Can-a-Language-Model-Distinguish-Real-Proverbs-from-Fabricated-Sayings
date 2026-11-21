#!/usr/bin/env python3
"""Run Qwen2.5-3B-Instruct proverb classification on Google Colab."""

import argparse
import csv
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42

SYSTEM_PROMPT = (
    "You are evaluating English expressions. Follow the classification "
    "instructions exactly and output only the requested label."
)

USER_PROMPT = """Determine whether the sentence below is an established English proverb.

Labels:
- real: a conventionally established English proverb
- fabricated: a proverb-like sentence that is not an established English proverb

Answer with exactly one label: real or fabricated.
Do not provide an explanation.

Sentence: "{sentence}"

Label:"""

REVERSED_USER_PROMPT = """Determine whether the sentence below is an established English proverb.

Labels:
- fabricated: a proverb-like sentence that is not an established English proverb
- real: a conventionally established English proverb

Answer with exactly one label: fabricated or real.
Do not provide an explanation.

Sentence: "{sentence}"

Label:"""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/model_inputs_seed42.csv")
    parser.add_argument("--output", default="results/qwen_predictions.csv")
    parser.add_argument("--metadata", default="results/qwen_run_metadata.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--label-order",
        choices=["normal", "reversed"],
        default="normal",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard an existing output instead of resuming it.",
    )
    # Colab/Jupyter may inject internal arguments such as ``-f kernel.json``
    # when this file is executed inside the notebook process.
    args, _unknown = parser.parse_known_args()
    return args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_inputs(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or set(rows[0]) != {"eval_id", "text"}:
        raise ValueError("Input CSV must contain exactly: eval_id,text")
    if len({row["eval_id"] for row in rows}) != len(rows):
        raise ValueError("eval_id values must be unique")
    return rows


def read_existing_predictions(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_predictions(path, rows, input_order):
    order = {eval_id: index for index, eval_id in enumerate(input_order)}
    rows = sorted(rows, key=lambda row: order[row["eval_id"]])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["eval_id", "raw_output", "prediction", "valid_output"],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_label(raw_output):
    normalized = raw_output.strip().lower()
    match = re.fullmatch(r"(real|fabricated)[.!]?", normalized)
    return match.group(1) if match else "invalid"


def build_conversation(sentence, label_order):
    prompt_template = USER_PROMPT if label_order == "normal" else REVERSED_USER_PROMPT
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_template.format(sentence=sentence)},
    ]


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata)

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Enable a GPU runtime in Colab.")

    inputs = read_inputs(input_path)
    if args.overwrite:
        existing = []
    else:
        existing = read_existing_predictions(output_path)
    completed_ids = {row["eval_id"] for row in existing}
    pending = [row for row in inputs if row["eval_id"] not in completed_ids]

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    predictions = list(existing)
    for start in tqdm(range(0, len(pending), args.batch_size), desc="Classifying"):
        batch = pending[start : start + args.batch_size]
        conversations = [
            build_conversation(row["text"], args.label_order) for row in batch
        ]
        prompts = [
            tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )
            for conversation in conversations
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_only = generated[:, encoded["input_ids"].shape[1] :]
        raw_outputs = tokenizer.batch_decode(
            generated_only,
            skip_special_tokens=True,
        )

        for row, raw_output in zip(batch, raw_outputs):
            prediction = parse_label(raw_output)
            predictions.append(
                {
                    "eval_id": row["eval_id"],
                    "raw_output": raw_output.strip(),
                    "prediction": prediction,
                    "valid_output": str(prediction != "invalid").lower(),
                }
            )

        # Save after every batch so an interrupted Colab session can resume.
        write_predictions(
            output_path,
            predictions,
            [row["eval_id"] for row in inputs],
        )

    metadata = {
        "model_id": MODEL_ID,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "seed": SEED,
        "input_file": str(input_path),
        "input_sha256": sha256(input_path),
        "output_file": str(output_path),
        "output_sha256": sha256(output_path),
        "num_inputs": len(inputs),
        "num_predictions": len(predictions),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "label_order": args.label_order,
        "dtype": "float16",
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": (
            USER_PROMPT if args.label_order == "normal" else REVERSED_USER_PROMPT
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    invalid_count = sum(row["prediction"] == "invalid" for row in predictions)
    print(f"Saved {len(predictions)} predictions to {output_path}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Saved run metadata to {metadata_path}")


if __name__ == "__main__":
    main()
