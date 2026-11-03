# Persian Offense Detector

A scikit-learn toolkit for binary classification of Persian comments as
**Neutral** or **Offensive**, using character-level TF-IDF and Persian-aware
text features.

[راهنمای فارسی](README.fa.md)

## Overview

The project refactors a compact Persian text-classification baseline into a
reusable package. It keeps the original modeling direction—Persian text
normalization, character n-gram TF-IDF, Logistic Regression, Random Forest,
and lightweight text-style features—while separating data validation,
training, evaluation, and inference.

## Capabilities

- Normalize common Arabic/Persian character variants and whitespace.
- Build character-level TF-IDF features (`char_wb`, n-grams 2–6).
- Extract lightweight text features such as length, punctuation, Persian
  character ratio, digit ratio, and repeated-character ratio.
- Compare Logistic Regression (text), Logistic Regression (combined), and
  Random Forest (text) candidates.
- Keep exact normalized-comment duplicates within the same data partition.
- Select a candidate using five-fold stratified group cross-validation on the
  training split.
- Evaluate the selected model once on a separate group-aware holdout split.
- Save a self-contained model artifact and provide a prediction CLI.
- Optionally create confusion-matrix, ROC, precision-recall, and calibration
  plots.

## Model and data scope

This is a research/portfolio baseline, not a validated production moderation
system. A group-aware evaluation on the supplied ParsOffensive workbook
achieved 0.8504 accuracy and 0.8333 macro-F1 on one holdout split; offensive
class recall was 0.6935 at the default 0.5 threshold. These results are
specific to that dataset and split. See
[the full evaluation report](docs/REAL_DATA_EVALUATION.md). Do not use
predictions as the sole basis for user sanctions or other high-impact decisions.
Human review is required.

The package focuses on text classification, evaluation, and inference.
Downstream business or economic analytics are outside its scope.

## Project structure

```text
.
├── .github/workflows/ci.yml
├── data/                         # Place the local dataset here
├── docs/
│   ├── DATA_SCHEMA.md
│   ├── MODEL_CARD.md
│   ├── REAL_DATA_EVALUATION.md
│   ├── real_data_cv_results.csv
│   └── real_data_holdout_metrics.json
├── scripts/
│   ├── predict.py
│   └── train.py
├── src/
│   ├── persian_offense_detector/
│   │   ├── data.py
│   │   ├── evaluation.py
│   │   ├── inference.py
│   │   ├── modeling.py
│   │   ├── text.py
│   │   └── training.py
│   └── train_offense_model.py     # Compatibility entry point
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── requirements-viz.txt
```

## Requirements

- Python 3.10 or newer
- Excel dataset in `.xlsx` format for training
- Internet access only for dependency installation
- `matplotlib` is optional and only needed when generating plots

## Dataset format

Place the approved workbook at `data/ParsOffensive.xlsx`. It must contain:

| Column | Expected values |
|---|---|
| `comment` | Persian comment text |
| `label` | `Neutral` / `Offensive`, or `0` / `1` |

Mapping: `Neutral = 0`, `Offensive = 1`. Missing rows are removed; unknown
labels raise a validation error. See [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md).

The dataset is not included in this repository. Confirm its source, privacy
constraints, and redistribution rights before sharing a dataset publicly.

## Windows quick start

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Train and evaluate:

```powershell
.\.venv\Scripts\python.exe -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx --output-dir artifacts
```

Generate diagnostic plots (optional):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-viz.txt
.\.venv\Scripts\python.exe -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx --output-dir artifacts --plots
```

Predict comments using the saved artifact:

```powershell
.\.venv\Scripts\python.exe -m persian_offense_detector.cli predict --model artifacts/persian_offense_detector.joblib "این یک متن نمونه است"
```

## Linux and macOS

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m persian_offense_detector.cli train --data data/ParsOffensive.xlsx
```

## Run tests and lint

```bash
python -m pytest -v
ruff check src scripts tests
```

CI runs tests and Ruff on Python 3.10, 3.11, and 3.12.

## Outputs

Training creates the following files in the selected output directory:

- `persian_offense_detector.joblib`: model pipeline and metadata.
- `cross_validation_results.csv`: candidate CV scores.
- `holdout_metrics.json`: metrics for the selected model on the holdout set.
- `training_summary.json`: run details, row counts, selected candidate, and metrics.
- `plots/`: optional diagnostic figures.

The holdout partition is not used for model selection. Exact normalized
comments are grouped together across holdout and cross-validation folds to
reduce duplicate leakage. See the evaluation report for the dataset audit and
remaining limitations. Do not compare repeated experiments on the same
holdout set as if it were an untouched final test set.

## License

No open-source license is included. All rights remain with the respective
rights holders unless the maintainer adds an explicit license.
