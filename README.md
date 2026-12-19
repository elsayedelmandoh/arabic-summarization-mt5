# Arabic Abstractive Summarization with mT5

An Arabic news summarizer: mT5-base fine-tuned on XL-Sum Arabic and measured against the trivial baselines it has to beat, with the notebook that trains and scores it, a CPU command line, and the competition work the project started from.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Demo](#demo)
- [Results](#results)
- [Kaggle notebook](#kaggle-notebook)
- [What is in the repository](#what-is-in-the-repository)
- [Licence](#licence)
- [Contributing](#contributing)
- [Author](#author)

## Overview

This project started as an entry for the Artificial Intelligence Competition (AIC), the AI track of the International Competition of Military Technical College (ICMTC). The competition notebooks, the validation data and the artifacts stay in the repository as they were submitted.

It now also answers the question those numbers could not. [XL-Sum Arabic](https://huggingface.co/datasets/csebuetnlp/xlsum) is used to fine-tune `google/mt5-base`, and the result is scored on 2,000 held-out articles against three trivial baselines and against the same checkpoint before training. The notebook that does it runs end to end on a free Kaggle T4, and it is in this repository as well as on Kaggle.

## Key Features

- **Fine-tuned mT5-base on XL-Sum Arabic:** ROUGE-1 0.2683, ROUGE-2 0.1172, ROUGE-L 0.2323 on 2,000 held-out articles, against 0.1536 / 0.0382 / 0.1138 for taking the article's first two sentences and 0.0322 / 0.0062 / 0.0301 for the same checkpoint without fine-tuning.
- **Reproducible on free hardware:** the training and evaluation notebook runs end to end on one Kaggle T4 in about six and a half hours.
- **CPU command line:** summarize an Arabic paragraph with the pinned base checkpoint and int8-quantized layers. No GPU and no API key.
- **One script regenerates the command-line ROUGE report and its chart.**

## How it works

### The fine-tuning notebook

- **Data:** XL-Sum Arabic v2.0 (`cc-by-nc-sa-4.0`), the BBC Arabic news summarization corpus from Hasan et al. (ACL 2021), 37,519 training, 4,689 validation and 4,689 test articles. It is downloaded from the dataset's own repository and checked against a pinned SHA-256, so every run uses the same bytes.
- **Training:** `google/mt5-base` for three epochs, Adafactor at a learning rate of 1e-3, 512-token inputs, 128-token summaries, an effective batch of 16, fp16 on one T4.
- **Decoding:** beam search with the settings chosen on the validation split, never on the test split.
- **Scoring:** `rouge_score` with whitespace tokens after punctuation removal and no English stemmer, one scorer for every system compared. The baselines are the first two sentences, the first sentence and the headline, none of which looks at the reference.

### The command line

`src/summarize.py` loads `eslamxm/mt5-base-arabic`, pinned to revision
`16fa82f4facb900388ce38930cf304ced4c6702c`, with the notebook's decoding settings:
`num_beams=4`, `max_length=100`, `early_stopping=True`. The 100-token limit applies to the
summary, not to the input paragraph, and the paragraph is passed whole because mT5 uses
relative position biases. Linear layers are dynamically quantized to int8 so generation is
practical on one CPU thread; that quantization is why output can differ from the original
notebook. No GPU, API key or fine-tuning step is involved: the published checkpoint is
used as it is, not the local fine-tuning checkpoint from `main_mt5_pp.ipynb`.

`src/evaluate.py` reads `input_text` and `target_text` from
`MODEL/labeled_validation_dataset.csv` (154 rows), regenerates a prediction for each row,
scores per-pair precision, recall and F1 for ROUGE-1, ROUGE-2 and ROUGE-L with the same
`rouge` package the notebook used, and averages across pairs. Empty predictions count as
zero rather than being dropped. [docs/evaluation.md](docs/evaluation.md) has the sampling,
resume and offline options.

## Setup

From the repository root on Linux x86-64 with Python 3.10:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/summarize.py --text 'افتتحت المكتبة العامة في المدينة قاعة جديدة للقراءة. وتوفر القاعة كتبا للأطفال ومقاعد للدراسة، كما تستضيف أنشطة أسبوعية مجانية لتشجيع القراءة بين طلاب المدارس.'
```

For a file, use `python src/summarize.py --input paragraph.txt`. The first run downloads about 2.3 GB of model weights. The model can omit or invent details, so check summaries against the original text before using them.

The notebook needs no setup of its own on Kaggle: it installs `rouge_score` and `wandb` and nothing else. Opened elsewhere, it needs Python with `torch`, `transformers`, `datasets` and `rouge_score`.

## Demo

[![Terminal recording showing the Arabic summarization command and its output](docs/media/demo-poster.png)](docs/media/demo.mp4)

The same recording is on YouTube at [youtu.be/mLFL4D4SiIw](https://youtu.be/mLFL4D4SiIw).

There is no hosted demo: the model is 2.3 GB, so the summarizer runs locally with the command above.

The video shows the raw model output. In this example, the model adds details that are not in the input.

## Results

![ROUGE F1 on 2,000 XL-Sum Arabic test articles: fine-tuned mT5-base 0.2683 / 0.1172 / 0.2323, against 0.1536 / 0.0382 / 0.1138 for the first two sentences, 0.1508 / 0.0386 / 0.1199 for the first sentence, 0.2950 / 0.1336 / 0.2627 for the headline and 0.0322 / 0.0062 / 0.0301 for the untuned checkpoint.](docs/images/rouge-xlsum-arabic-test.png)

ROUGE F1 on 2,000 held-out XL-Sum Arabic test articles:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Fine-tuned mT5-base | **0.2683** | **0.1172** | **0.2323** |
| Untuned mT5-base | 0.0322 | 0.0062 | 0.0301 |
| First two sentences | 0.1536 | 0.0382 | 0.1138 |
| First sentence | 0.1508 | 0.0386 | 0.1199 |
| Headline | 0.2950 | 0.1336 | 0.2627 |

The fine-tuned model beats both sentence-copying baselines by about 75% on ROUGE-1, and beats the untuned checkpoint roughly eight times over: fine-tuning, not the base model, is what makes this work.

Copying the article headline scores higher than the model, and that row stays in on purpose. A BBC Arabic headline is itself a one-line summary of the same article, and the reference summaries restate its wording, so the title is a strong lexical baseline on this data. It is not a summarizer: it cannot say anything the headline did not already say, and it has nothing to output on text that arrives without one. The fine-tuned model is the only system here that reads the article and writes a sentence of its own, which is why it wins wherever a title does not exist to copy.

On the competition's own 154-row validation set the picture reverses:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Fine-tuned mT5-base | 0.1405 | 0.0401 | 0.0994 |
| First two sentences | 0.2573 | 0.1127 | 0.2004 |

Those references average about 88 words, while the XL-Sum summaries the model was trained on average about 24, so the model writes a short news summary against a long reference and loses on overlap however good the summary is. This is a limitation of the model's training target on that set, not a hidden result: the set is kept here so the two measurements can be compared.

What the notebook does not claim: ROUGE measures word overlap with one reference, not factual correctness. The model does occasionally invent a detail (a name, a number) that the article does not contain, so its summaries need checking before use.

The raw metrics behind the table are in [docs/results/rouge-xlsum.json](docs/results/rouge-xlsum.json).

### The command line on the competition set

The CPU script runs the base checkpoint `eslamxm/mt5-base-arabic`, with no fine-tuning, on all 154 competition pairs and scores ROUGE-1 0.1033, ROUGE-2 0.0220, ROUGE-L 0.0822 with the English-stemming `rouge` package. It measures the command-line path, not the fine-tuned model above.

![Measured macro ROUGE F1 on all 154 validation pairs: ROUGE-1 0.1033, ROUGE-2 0.0220, ROUGE-L 0.0822.](docs/images/mt5-rouge.png)

Regenerate it with:

```bash
python src/evaluate.py --output docs/results/rouge.json --predictions docs/results/validation-predictions.jsonl --plot docs/images/mt5-rouge.png
```

That downloads the pinned checkpoint, summarizes every row on the CPU and rewrites the three files. Add `--checkpoint progress.jsonl` to resume an interrupted run, or `--sample-size 20` for a quick pass. The raw metrics are in [docs/results/rouge.json](docs/results/rouge.json), the predictions in [docs/results/validation-predictions.jsonl](docs/results/validation-predictions.jsonl), and the notes in [docs/evaluation.md](docs/evaluation.md).

## Kaggle notebook

[Arabic Summarization mT5 on Kaggle](https://www.kaggle.com/code/elsayedelmandoh/arabic-summarization-mt5) is the notebook that produced the table above. The same file is in this repository as [`kaggle_mt5_xlsum.ipynb`](kaggle_mt5_xlsum.ipynb), cell for cell the version published on Kaggle.

To run it: open it on Kaggle, set the accelerator to a T4 GPU, turn internet on, and Run All. It downloads the dataset, fine-tunes, picks the decoding on the validation split, and prints and saves the scores. The published run took 6 hours 31 minutes on 2 x Tesla T4, with Python 3.13.16 and PyTorch 2.11.0.

The run is logged to Weights & Biases: [project](https://forge.coreweave.com/wandb/four4/arabic-summarization-mt5) and [run](https://forge.coreweave.com/wandb/four4/arabic-summarization-mt5/runs/td10966v). It records the training configuration, the training loss at every logged step, and the fifteen ROUGE scores behind the table, five systems by three metrics. The logging needs a `WANDB_API_KEY` secret on the notebook; without one the notebook says so and finishes anyway.

## What is in the repository

| Path | What it is |
| --- | --- |
| `kaggle_mt5_xlsum.ipynb` | the Kaggle notebook: fine-tunes mT5-base on XL-Sum Arabic and produces every number in [Results](#results) |
| `src/summarize.py` | the CLI that summarizes one paragraph |
| `src/evaluate.py` | regenerates predictions, ROUGE and the chart |
| `tests/test_evaluation.py` | unit tests for the scoring and sampling |
| `docs/results/rouge-xlsum.json` | the XL-Sum run's metrics, as printed by the notebook |
| `docs/images/rouge-xlsum-arabic-test.png` | the chart in [Results](#results), drawn from `rouge-xlsum.json` |
| `MODEL/labeled_validation_dataset.csv`, `.jsonl` | the competition validation set: 154 `input_text`/`target_text` pairs. The CSV is the one `src/evaluate.py` reads |
| `labeled_validation_dataset.csv` | a second copy of the same set at the repository root, kept as it arrived. It is 5 bytes different from the `MODEL/` copy and the evaluation does not read it |
| `docs/results/rouge.json`, `validation-predictions.jsonl` | the command-line run's metrics and the 154 predictions they were computed from, with the dataset checksum |
| `docs/images/mt5-rouge.png` | the command-line chart, drawn from `rouge.json` |
| `docs/evaluation.md` | how the command-line inference and scoring work, including the caveats |
| `docs/media/demo.mp4`, `demo-poster.png` | the terminal recording and its poster frame |
| `main_mT5.ipynb`, `main_mt5_pp.ipynb`, `main_T5.ipynb`, `main-1.ipynb`, `MODEL/main.ipynb` | the competition notebooks: the mT5 run, the post-processed run, the T5 run, and two copies of the same notebook |
| `docs/figures/fig-aic.png` | the historical results figure from the competition notebooks |
| `generated_summary.csv` | summaries generated during the competition work |
| `new_submission.zip` | the submission archive: one `predictions.jsonl` dated 3 July 2023 |
| `دعوة مدير الكلية الفنية العسكرية.pdf` | the Military Technical College's invitation letter, scanned |
| `IMG-20230627-WA0036.jpg`, `IMG-20230627-WA0056.jpg` | two photographs carried over from the original upload; nothing in the code or the README uses them |

The competition notebooks are the record of the competition work. `src/` is the part that runs, and the numbers under [The command line on the competition set](#the-command-line-on-the-competition-set) come from `src/evaluate.py`, not from them: their figure is a separate, older run and is not mixed into the chart.

## Licence

This repository is MIT licensed; see [LICENSE](LICENSE).

- The command-line checkpoint [`eslamxm/mt5-base-arabic`](https://huggingface.co/eslamxm/mt5-base-arabic) is Apache-2.0; it is downloaded, not redistributed here.
- The fine-tuning base model `google/mt5-base` is Apache-2.0, downloaded by the notebook at run time.
- The `rouge` package used by the command line and `rouge_score` used by the notebook are both Apache-2.0.
- XL-Sum Arabic is `cc-by-nc-sa-4.0`. The notebook downloads it from the dataset's own repository at run time and does not redistribute it; the numbers in [Results](#results) are measured on that dataset, and its licence is non-commercial.
- The validation set, the invitation letter and the submission archive came from the competition, not from this project. The MIT licence above covers the code, the docs and the charts written here, not those files.

## Contributing

Issues and pull requests are welcome. Run `python -m unittest discover -s tests` before submitting changes.

## Author

Elsayed Elmandoh, NLP/LLM Engineer. [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
