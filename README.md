# Our Ancestors Never Said That: Can a Language Model Distinguish Real Proverbs from Fabricated Sayings?

This repository contains the dataset, Colab notebook, inference code, saved predictions, and evaluation outputs for a study of whether Qwen2.5-3B-Instruct can distinguish established English expressions from fabricated proverb-like sayings.

## Main results

| System | Accuracy | Macro-F1 | Real accuracy | Fabricated accuracy |
|---|---:|---:|---:|---:|
| Wiktionary retrieval | 83.5% | 83.0% | 67.0% | 100.0% |
| Qwen2.5-3B-Instruct | 76.5% | 76.5% | 80.0% | 73.0% |

- Altered false-acceptance rate: 30%
- Novel false-acceptance rate: 24%
- High-frequency real accuracy: 76%
- Low-frequency real accuracy: 84%
- Label-order agreement: 95% (38/40)

## Recommended execution

Open `nlp_hw2.ipynb` in Google Colab, select a GPU runtime, and run the cells from top to bottom. The notebook performs the following steps:

1. Prepare shuffled model inputs and the separate answer key.
2. Run the Wiktionary retrieval baseline.
3. Run the main Qwen inference on 200 items.
4. Prepare the 40-item label-order subset.
5. Run Qwen with the label definitions in reversed order.
6. Evaluate label-order agreement.
7. Produce the quantitative result tables.
8. Generate random success/failure cases and disagreement analysis.

Install inference dependencies in Colab before running the notebook if they are not already available:

```bash
pip install -r requirements.txt
```

The existing Qwen prediction files are included, so the evaluation steps can be rerun without repeating GPU inference.

## Command-line reproduction

Run the following commands from the repository root:

```bash
python3 scripts/prepare_eval.py
python3 scripts/run_baselines.py

python3 scripts/run_qwen_colab.py \
  --input results/model_inputs_seed42.csv \
  --output results/qwen_predictions.csv \
  --metadata results/qwen_run_metadata.json \
  --batch-size 8 \
  --max-new-tokens 8 \
  --overwrite

python3 scripts/prepare_label_order_check.py

python3 scripts/run_qwen_colab.py \
  --input results/label_order_inputs_seed42.csv \
  --output results/qwen_label_order_predictions.csv \
  --metadata results/qwen_label_order_metadata.json \
  --batch-size 8 \
  --max-new-tokens 8 \
  --label-order reversed \
  --overwrite

python3 scripts/evaluate_label_order.py
python3 scripts/evaluate_qwen.py
python3 scripts/generate_analysis_examples.py
```

Do not paste `scripts/run_qwen_colab.py` directly into a notebook cell. Invoke it with `!python3` as shown in `nlp_hw2.ipynb`; otherwise Jupyter's internal `-f` argument may interfere with command-line parsing.

## Environment

The Qwen experiments were run in a Google Colab GPU runtime with the following settings:

- Model: `Qwen/Qwen2.5-3B-Instruct`
- GPU: NVIDIA Tesla T4
- Precision: float16
- Transformers: 5.22.1
- Batch size: 8
- Maximum new tokens: 8
- Decoding: greedy (`do_sample=False`)
- Seed: 42

The non-neural data and evaluation scripts use only the Python standard library.

## Random seeds

- Dataset shuffle: 42
- Qwen inference: 42
- Label-order subset: 42
- H1 bootstrap: 42
- H2 bootstrap: 43
- Qualitative example sampling: 42
- Bootstrap resamples: 10,000

## Files

### Notebook and scripts

- `nlp_hw2.ipynb`: complete Colab execution order
- `scripts/prepare_eval.py`: creates blind model inputs and the answer key
- `scripts/run_baselines.py`: runs the Wiktionary retrieval baseline
- `scripts/run_qwen_colab.py`: runs main or reversed-label Qwen inference
- `scripts/prepare_label_order_check.py`: samples the 40-item control subset
- `scripts/evaluate_label_order.py`: calculates label-order agreement
- `scripts/evaluate_qwen.py`: produces the main, category, and hypothesis results
- `scripts/generate_analysis_examples.py`: samples cases and analyzes errors

### Source data

- `final_dataset_200.csv`: complete balanced dataset
- `real_proverbs_100.csv`: verified real-expression records
- `altered_sayings_50.csv`: altered sayings and source links
- `novel_sayings_50.csv`: independently written sayings
- `wiktionary_proverbs_reference.csv`: frozen 1,598-entry retrieval inventory

### Saved model outputs

- `results/qwen_predictions.csv`: main predictions for 200 items
- `results/qwen_run_metadata.json`: main inference prompt and environment
- `results/qwen_label_order_predictions.csv`: reversed-label predictions for 40 items
- `results/qwen_label_order_metadata.json`: reversed-label inference settings

### Generated evaluation outputs

- `results/model_inputs_seed42.csv` and `results/answer_key_seed42.csv`: shuffled blind input and answer key
- `results/label_order_inputs_seed42.csv`: fixed 40-item control subset
- `results/main_results.csv`: Qwen and retrieval comparison
- `results/category_results.csv`: performance by the four data categories
- `results/hypothesis_results.csv`: H1/H2 differences and bootstrap intervals
- `results/qwen_metrics.json`: complete quantitative metrics
- `results/qwen_errors.csv`: all 47 Qwen errors
- `results/label_order_results.json`: label-order agreement
- `results/label_order_changed_items.csv`: the two changed predictions
- `results/sampled_examples.csv`: seeded random success/failure examples
- `results/model_disagreements.csv`: Qwen/retrieval disagreements
- `results/analysis_summary.csv`: analysis summary

## Output-to-table map

| Reported content | Output | Reproduction command |
|---|---|---|
| Main system results | `results/main_results.csv` | `python3 scripts/evaluate_qwen.py` |
| Category results | `results/category_results.csv` | `python3 scripts/evaluate_qwen.py` |
| H1 and H2 | `results/hypothesis_results.csv` | `python3 scripts/evaluate_qwen.py` |
| Label-order control | `results/label_order_results.json` | `python3 scripts/evaluate_label_order.py` |
| Random examples and errors | `results/sampled_examples.csv`, `results/qwen_errors.csv` | `python3 scripts/generate_analysis_examples.py` |

The retrieval inventory is frozen in the repository, so reproduction does not depend on the current contents of Wiktionary.

## References

Azime, Israel Abebe, et al. 2025. ProverbEval: Exploring LLM Evaluation Challenges for Low-resource Language Understanding. Findings of NAACL 2025, pages 6265–6281.

Goren, Gamze, and Carlo Strapparava. 2024. Context Matters: Enhancing Metaphor Recognition in Proverbs. Proceedings of LREC-COLING 2024, pages 3825–3830.

Kim, Jisu, Youngwoo Shin, Uiji Hwang, Jihun Choi, Richeng Xuan, and Taeuk Kim. 2025. Memorization or Reasoning? Exploring the Idiom Understanding of LLMs. Proceedings of EMNLP 2025, pages 21678–21699.

Lee, Jaechan, Alisa Liu, Orevaoghene Ahia, Hila Gonen, and Noah A. Smith. 2023. That Was the Last Straw, We Need More: Are Translation Systems Sensitive to Disambiguating Context? Findings of EMNLP 2023, pages 4555–4569.

Liu, Chen Cecilia, Fajri Koto, Timothy Baldwin, and Iryna Gurevych. 2024. Are Multilingual LLMs Culturally-Diverse Reasoners? An Investigation into Multicultural Proverbs and Sayings. Proceedings of NAACL 2024, pages 2016–2039.

Yang, An, et al. 2024. Qwen2.5 Technical Report. arXiv preprint arXiv:2412.15115.

## Course Project

This project was conducted as part of the Natural Language Processing course at Hanyang University (HYU).

## HW3 final experiments

See [the HW3 experiment files and reproduction commands](hw3/README.md).
