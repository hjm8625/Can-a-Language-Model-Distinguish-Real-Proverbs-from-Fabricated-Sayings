#!/usr/bin/env python3
"""Save first-response real-label probabilities for the HW3 aligned prompt."""

import argparse
import csv
import json
from pathlib import Path

from run_qwen_aligned import USER_PROMPT


def label_token_ids(tokenizer, label):
    """Find single tokens that decode to the label, allowing a leading space."""
    token_ids = set()
    for spelling in (label, f" {label}"):
        ids = tokenizer.encode(spelling, add_special_tokens=False)
        if len(ids) == 1 and tokenizer.decode(ids).strip() == label:
            token_ids.add(ids[0])
    if not token_ids:
        raise ValueError(f"No single token found for {label!r}")
    return sorted(token_ids)


def main():
    folder = Path("results") if Path(__file__).resolve().parent.name == "scripts" else Path(".")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=folder / "model_inputs_seed42.csv")
    parser.add_argument("--output", type=Path, default=folder / "qwen_aligned_scores.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--revision", help="Optional Hugging Face model commit SHA.")
    args = parser.parse_args()
    metadata_path = args.output.with_suffix(".json")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.resolve() == args.input.resolve():
        parser.error("--output must differ from --input")
    if args.output.exists() or metadata_path.exists():
        parser.error("Output already exists. Choose a new --output path.")

    import torch
    import transformers
    from run_qwen_colab import MODEL_ID, SEED, SYSTEM_PROMPT, read_inputs, set_seed, sha256
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm.auto import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime in Colab.")

    inputs = read_inputs(args.input)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=args.revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    real_ids = label_token_ids(tokenizer, "real")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=args.revision, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    rows = []
    for start in tqdm(range(0, len(inputs), args.batch_size), desc="Scoring"):
        batch = inputs[start : start + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT.format(sentence=row["text"])},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.inference_mode():
            # Match generation's position IDs for batches with left padding.
            position_ids = encoded.attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(encoded.attention_mask == 0, 1)
            logits = model(
                **encoded, position_ids=position_ids, use_cache=False
            ).logits[:, -1, :]
            probabilities = logits.float().softmax(dim=-1)
            real_scores = probabilities[:, real_ids].sum(dim=-1).tolist()
        for row, real in zip(batch, real_scores):
            rows.append({"eval_id": row["eval_id"], "real_probability": real})

    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "model_id": MODEL_ID,
        "model_revision": args.revision or getattr(model.config, "_commit_hash", None),
        "input_sha256": sha256(args.input),
        "output_sha256": sha256(args.output),
        "num_scores": len(rows),
        "batch_size": args.batch_size,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT,
        "real_token_ids": real_ids,
        "score_definition": "Sum of full-vocabulary softmax probabilities for the label's single-token spellings at the first assistant position.",
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
    }
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved {len(rows)} scores to {args.output} and metadata to {metadata_path}")


if __name__ == "__main__":
    main()
