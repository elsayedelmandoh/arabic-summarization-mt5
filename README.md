# Arabic Abstractive Summarization with mT5

Summarize an Arabic paragraph from the command line using the same fine-tuned mT5-base checkpoint as the competition notebook.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Demo](#demo)
- [Results](#results)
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

## Contributing

Issues and pull requests are welcome. Run `python -m unittest discover -s tests` before submitting changes.

## Author

Elsayed Elmandoh, NLP/LLM Engineer. [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
