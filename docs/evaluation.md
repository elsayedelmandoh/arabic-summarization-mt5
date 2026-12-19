# Inference and evaluation

`main_mT5.ipynb` loads `eslamxm/mt5-base-arabic` for summarization. The CLI pins that checkpoint to `16fa82f4facb900388ce38930cf304ced4c6702c` and reuses the notebook's beam search settings (`num_beams=4`, `max_length=100`, `early_stopping=True`). It loads the published weights, not the separate local fine-tuning checkpoint from `main_mt5_pp.ipynb`. Linear layers are dynamically quantized to int8 for x86 CPU inference, so outputs may differ from the original notebook. The 100-token limit applies to generation, not the input paragraph. If the exact checkpoint is already downloaded, both commands accept `--model-dir` to work offline.

`src/evaluate.py` reads `input_text` and `target_text` from `MODEL/labeled_validation_dataset.csv`. With `--sample-size N`, it chooses zero-based rows `i * len(rows) // N` for `i` from zero through `N - 1`. With no sample size it runs all rows. It regenerates predictions, then uses the same `rouge` package as the notebook to calculate per-pair precision, recall, and F1 for ROUGE-1, ROUGE-2 and ROUGE-L. The report averages each score across pairs. Empty predictions count as zero rather than being dropped. ROUGE measures text overlap and does not check whether a summary is factually correct.

The checked-in full-validation run includes original row numbers, predictions, raw metrics, and the validation CSV checksum. The figure is generated from the same raw metrics. The recorded results used Python 3.10, the CPU PyTorch wheel, and its x86 quantization backend. Processing the full validation set on a CPU can take much longer than the example sample.

To checkpoint a run, add `--checkpoint progress.jsonl`. Optionally add `--max-new-rows 10` to stop after ten additional predictions and rerun the same command to continue. This writes the result artifacts only when all selected rows have been processed.

The Kaggle notebook in this repository measures something else: `google/mt5-base` fine-tuned on XL-Sum Arabic and scored with `rouge_score` on 2,000 held-out articles. Different data, different model and a different scorer, so its numbers and the ones above are not comparable with each other.
