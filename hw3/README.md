# HW3 final experiments

The final benchmark contains 400 expressions, with 100 in each category.
`final_eval/` contains the exact shuffled model inputs, answer key, saved predictions,
run metadata, and evaluation summaries. The repository root contains the original
200-item experiment and the frozen Wiktionary reference inventory reused in HW3.

From the repository root, reproduce the final model and retrieval metrics from the
saved files with:

```bash
python hw3/evaluate_expanded_models.py \
  --inputs hw3/final_eval/expanded_model_inputs_seed42.csv \
  --answer-key hw3/final_eval/expanded_answer_key_seed42.csv \
  --results-dir hw3/final_eval --output /tmp/hw3-model-metrics.json \
  --oanc-counts hw3/real_expansion_oanc_counts.csv
python hw3/run_expanded_retrieval.py --output-dir /tmp/hw3-retrieval
```

For fresh inference, use a GPU runtime and Transformers 5.24.1, with PyTorch,
Accelerate, and tqdm installed. The saved metadata records the original runtime
versions. Llama requires approved Hugging Face model access and authentication.

```bash
for model in qwen3b qwen1.5b llama3b; do
  python hw3/run_expanded_model.py --model "$model" \
    --input hw3/final_eval/expanded_model_inputs_seed42.csv \
    --output-dir /tmp/hw3-fresh-predictions
done
```

The aligned Qwen probability scores and paired predictions are from the original
200-item input in `results/model_inputs_seed42.csv`. The frozen baseline's
similarity scores for that input are in `results/retrieval_baseline_predictions.csv`.
The subtype CSVs contain AI-assisted annotations. The 400-item dataset includes
source links, and a dataset-wide release license has not been selected.
