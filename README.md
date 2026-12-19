# Arabic Abstractive Summarization with mT5

Summarize an Arabic paragraph from the command line, and see what fine-tuning mT5-base on XL-Sum Arabic buys over the trivial baselines it has to beat: measured ROUGE on 2,000 held-out articles in the [Kaggle notebook](#kaggle-notebook-fine-tuned-mt5-on-xl-sum).

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Demo](#demo)
- [Results](#results)
- [Kaggle notebook: fine-tuned mT5 on XL-Sum](#kaggle-notebook-fine-tuned-mt5-on-xl-sum)
- [Experiment tracking](#experiment-tracking)
- [What is in the repository](#what-is-in-the-repository)
- [Licence](#licence)
- [Contributing](#contributing)
- [Author](#author)

## Overview

This project was developed for the [Artificial Intelligence Competition (AIC)](https://aic.conferences.ekb.eg/), the AI track of the [International Competition of Military Technical College (ICMTC)](https://www.mtc.edu.eg/mtcwebsite/Competition.aspx). The original notebooks, validation data, and competition artifacts remain in the repository.

## Key Features

- Summarize Arabic text directly or read a UTF-8 text file.
- Run on an x86-64 CPU with a pinned [`eslamxm/mt5-base-arabic` checkpoint](https://huggingface.co/eslamxm/mt5-base-arabic) and dynamically quantized linear layers. No GPU or API key is required.
- Regenerate the validation predictions, ROUGE report, and results chart with the evaluation script.
- Fine-tune mT5-base on XL-Sum Arabic on a free Kaggle GPU and reproduce the ROUGE comparison in the [Kaggle notebook](#kaggle-notebook-fine-tuned-mt5-on-xl-sum).

## How it works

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

## Demo

[![Terminal recording showing the Arabic summarization command and its output](docs/media/demo-poster.png)](docs/media/demo.mp4)

The same recording is on YouTube at [youtu.be/mLFL4D4SiIw](https://youtu.be/mLFL4D4SiIw).

There is no hosted demo: the model is 2.3 GB, so the summarizer runs locally with the command above.

The video shows the raw model output. In this example, the model adds details that are not in the input.

## Results

![Measured macro ROUGE F1 on all 154 validation pairs: ROUGE-1 0.1033, ROUGE-2 0.0220, ROUGE-L 0.0822.](docs/images/mt5-rouge.png)

The chart reports a fresh run on all 154 pairs in the [competition validation set](MODEL/labeled_validation_dataset.csv). The historical [notebook](main_mT5.ipynb) and its [original results figure](docs/figures/fig-aic.png) record a separate run; their numbers are not used in this chart.

```bash
python src/evaluate.py --predictions docs/results/validation-predictions.jsonl
```

See the [raw metrics](docs/results/rouge.json), [predictions](docs/results/validation-predictions.jsonl), and [evaluation notes](docs/evaluation.md). Add `--checkpoint progress.jsonl` to resume a CPU run if it is interrupted.

These numbers are the CPU command-line path on the competition set. The fine-tuned model, its training run and the comparison against the baselines are in the next section.

## Kaggle notebook: fine-tuned mT5 on XL-Sum

[Arabic Summarization mT5 on Kaggle](https://www.kaggle.com/code/elsayedelmandoh/arabic-summarization-mt5) runs end to end on a free Kaggle T4 and reproduces every number below. The same notebook is in this repository as [`kaggle_mt5_xlsum.ipynb`](kaggle_mt5_xlsum.ipynb), cell for cell the version published on Kaggle.

What it does:

- Downloads [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) Arabic v2.0 (`cc-by-nc-sa-4.0`), the BBC Arabic news summarization corpus from Hasan et al. (ACL 2021), and checks the archive against a pinned SHA-256 so every run uses the same bytes.
- Fine-tunes `google/mt5-base` on the 37,519-article training split: 3 epochs, Adafactor at a learning rate of 1e-3, 512-token inputs, 128-token summaries, an effective batch of 16, about six hours on one T4.
- Chooses the beam-search settings on the validation split, never on the test split, then scores on 2,000 test articles.

ROUGE F1 on 2,000 XL-Sum Arabic test articles, one scorer for every system (`rouge_score`, whitespace tokens after punctuation removal, no English stemmer):

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Fine-tuned mT5-base | **0.2683** | **0.1172** | **0.2323** |
| Untuned mT5-base | 0.0322 | 0.0062 | 0.0301 |
| First two sentences | 0.1536 | 0.0382 | 0.1138 |
| First sentence | 0.1508 | 0.0386 | 0.1199 |
| Headline | 0.2950 | 0.1336 | 0.2627 |

![ROUGE F1 for the fine-tuned model and the four comparison systems on 2,000 XL-Sum Arabic test articles](docs/images/rouge-xlsum-arabic-test.png)

The fine-tuned model beats both sentence-copying baselines by about 75% on ROUGE-1, and beats the untuned checkpoint roughly eight times over: fine-tuning, not the base model, is what makes this work.

Copying the article headline scores higher than the model, and that row stays in on purpose. A BBC Arabic headline is itself a one-line summary of the same article, and the reference summaries restate its wording, so the title is a strong lexical baseline on this data. It is not a summarizer: it cannot say anything the headline did not already say, and it has nothing to output on text that arrives without one. The fine-tuned model is the only system here that reads the article and writes a sentence of its own, which is why it wins wherever a title does not exist to copy.

On the competition's own 154-row validation set the picture reverses:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| Fine-tuned mT5-base | 0.1405 | 0.0401 | 0.0994 |
| First two sentences | 0.2573 | 0.1127 | 0.2004 |

Those references average about 88 words, while the XL-Sum summaries the model was trained on average about 24, so the model writes a short news summary against a long reference and loses on overlap however good the summary is. This is a limitation of the model's training target on that set, not a hidden result: the set is kept here so the two measurements can be compared.

### Second version: what changed and why

The earlier version of this notebook lost to a trivial baseline. The reason was not that mT5 is bad at Arabic; it was four things in the notebook itself, and each one is fixed in this version:

- **It never fine-tuned anything.** It loaded the base Arabic checkpoint `eslamxm/mt5-base-arabic` and asked it to summarize, so the model in that comparison was not a summarizer at all. What replaced it: `google/mt5-base` fine-tuned for three epochs on 37,519 XL-Sum Arabic article and summary pairs.
- **It scored a small slice of one set.** Forty rows of the 154-row competition set, picked at even intervals, and its own closing note admitted that was "not enough to publish a benchmark number". What replaced it: 2,000 held-out XL-Sum test articles, the same rows for every system compared.
- **The baseline was allowed to peek at the answer.** It cut the first sentences to the same length as the reference summary (`len(reference) * 1.2` words), so the "lazy" baseline knew how long the summary should be before it started. What replaced it: fixed rules that never look at the reference, namely the first two sentences, the first sentence and the headline.
- **It scored Arabic with an English scorer.** It used `rouge==1.0.1`, whose tokenization and stemming are built for English. What replaced it: `rouge_score` with whitespace tokens after punctuation removal and no stemmer, one scorer for the model and every baseline.

The effect is the difference between the two headline numbers: ROUGE-1 0.1033 for a base checkpoint on 154 rows, against 0.2683 for the fine-tuned model on 2,000 held-out articles.

What the notebook does not claim: ROUGE measures word overlap with one reference, not factual correctness. The model does occasionally invent a detail (a name, a number) that the article does not contain, so its summaries need checking before use.

## Experiment tracking

The fine-tuning run is logged to Weights & Biases, where every number in the table above can be inspected:

- Project: [arabic-summarization-mt5](https://forge.coreweave.com/wandb/four4/arabic-summarization-mt5)
- Run: [mt5-base-xlsum-arabic](https://forge.coreweave.com/wandb/four4/arabic-summarization-mt5/runs/td10966v)

The run records the training configuration (model, dataset, three epochs, learning rate 1e-3 with Adafactor, batch 8 with 2 accumulation steps, 512-token inputs and 128-token summaries), the training loss at every logged step, and the fifteen ROUGE scores behind the comparison, five systems by three metrics. It ran 6 hours 31 minutes on 2 x Tesla T4.

## What is in the repository

| Path | What it is |
| --- | --- |
| `src/summarize.py` | the CLI that summarizes one paragraph |
| `src/evaluate.py` | regenerates predictions, ROUGE and the chart |
| `tests/test_evaluation.py` | unit tests for the scoring and sampling |
| `MODEL/labeled_validation_dataset.csv`, `.jsonl` | the competition validation set: 154 `input_text`/`target_text` pairs. The CSV is the one `src/evaluate.py` reads |
| `labeled_validation_dataset.csv` | a second copy of the same set at the repository root, kept as it arrived. It is 5 bytes different from the `MODEL/` copy and the evaluation does not read it |
| `docs/results/rouge.json`, `validation-predictions.jsonl` | the measured metrics and the 154 predictions they were computed from, with the dataset checksum |
| `docs/images/mt5-rouge.png` | the chart in [Results](#results), drawn from `rouge.json` |
| `docs/media/demo.mp4`, `demo-poster.png` | the terminal recording and its poster frame |
| `docs/evaluation.md` | how inference and scoring work, including the caveats |
| `kaggle_mt5_xlsum.ipynb` | the Kaggle notebook: fine-tunes mT5-base on XL-Sum Arabic and produces every number in [Kaggle notebook](#kaggle-notebook-fine-tuned-mt5-on-xl-sum) |
| `docs/images/rouge-xlsum-arabic-test.png` | the chart in [Kaggle notebook](#kaggle-notebook-fine-tuned-mt5-on-xl-sum), drawn from the run's `rouge.json` |
| `main_mT5.ipynb`, `main_mt5_pp.ipynb`, `main_T5.ipynb`, `main-1.ipynb`, `MODEL/main.ipynb` | the competition notebooks: the mT5 run, the post-processed run, the T5 run, and two copies of the same notebook |
| `docs/figures/fig-aic.png` | the historical results figure from the notebooks |
| `generated_summary.csv` | summaries generated during the competition work |
| `new_submission.zip` | the submission archive: one `predictions.jsonl` dated 3 July 2023 |
| `دعوة مدير الكلية الفنية العسكرية.pdf` | the Military Technical College's invitation letter, scanned |
| `IMG-20230627-WA0036.jpg`, `IMG-20230627-WA0056.jpg` | two photographs carried over from the original upload; nothing in the code or the README uses them |

The notebooks are the record of the competition work. `src/` is the part that runs, and the
numbers in [Results](#results) come from `src/evaluate.py`, not from the notebooks: the
notebook figure is a separate, older run and is not mixed into the chart.

## Licence

This repository is MIT licensed; see [LICENSE](LICENSE).

- The base checkpoint [`eslamxm/mt5-base-arabic`](https://huggingface.co/eslamxm/mt5-base-arabic)
  is Apache-2.0; it is downloaded, not redistributed here.
- The `rouge` package used for scoring is Apache-2.0.
- The validation set, the invitation letter and the submission archive came from the
  competition, not from this project. The MIT licence above covers the code, the docs and
  the charts written here, not those files.
- XL-Sum Arabic is `cc-by-nc-sa-4.0`. The Kaggle notebook downloads it from the dataset's
  own repository at run time and does not redistribute it; the numbers in
  [Kaggle notebook](#kaggle-notebook-fine-tuned-mt5-on-xl-sum) are measured on that dataset.

## Contributing

Issues and pull requests are welcome. Run `python -m unittest discover -s tests` before submitting changes.

## Author

Elsayed Elmandoh, NLP/LLM Engineer. [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
