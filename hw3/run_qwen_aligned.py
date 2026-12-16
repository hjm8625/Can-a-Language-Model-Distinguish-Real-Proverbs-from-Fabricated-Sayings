#!/usr/bin/env python3
"""Run the HW3 aligned prompt on the unchanged HW2 evaluation inputs."""

import argparse
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent

USER_PROMPT = """Determine whether the expression below is a conventionally established English expression of one of the types listed below.

Labels:
- real: a conventionally established English proverb, saying, idiom, or proverbial phrase
- fabricated: a proverb-like expression that is not conventionally established as any of those types

Answer with exactly one label: real or fabricated.
Do not provide an explanation.

Expression: "{sentence}"

Label:"""


def main():
    # Colab supports uploaded files side by side or the HW2 scripts/results layout.
    output_dir = Path("results") if SCRIPT_DIR.name == "scripts" else Path(".")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=output_dir / "model_inputs_seed42.csv")
    parser.add_argument("--output", type=Path, default=output_dir / "qwen_aligned_predictions.csv")
    parser.add_argument("--metadata", type=Path, default=output_dir / "qwen_aligned_metadata.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input CSV not found: {args.input}")
    if not (SCRIPT_DIR / "run_qwen_colab.py").is_file():
        parser.error("Place run_qwen_colab.py alongside run_qwen_aligned.py.")

    # Reuse the submitted runner and its inference defaults for the paired comparison.
    sys.path.insert(0, str(SCRIPT_DIR))
    import run_qwen_colab

    run_qwen_colab.USER_PROMPT = USER_PROMPT
    sys.argv[1:] = [
        "--input", str(args.input),
        "--output", str(args.output),
        "--metadata", str(args.metadata),
        "--batch-size", str(args.batch_size),
    ]
    if args.overwrite:
        sys.argv.append("--overwrite")
    run_qwen_colab.main()


if __name__ == "__main__":
    main()
