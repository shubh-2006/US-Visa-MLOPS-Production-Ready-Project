# EasyVisa Lab

[![Benchmark checks](https://github.com/shubh-2006/US-Visa-MLOPS-Production-Ready-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shubh-2006/US-Visa-MLOPS-Production-Ready-Project/actions/workflows/ci.yml)

A machine learning benchmark for historical visa case outcomes, with reproducible data ingestion, model evaluation, versioned artifacts and a FastAPI dashboard for scenario testing and model analysis.

The application is tested locally, including in Docker; no public service is currently deployed. It is a retrospective benchmark, not an immigration eligibility or decision system.

## Results

The registered model is a class-weighted Random Forest with three-fold sigmoid calibration and a fixed Denied threshold of 0.40.

| Metric | Validation | Holdout |
| --- | ---: | ---: |
| Accuracy | 73.21% | 72.76% |
| Macro F1 | 69.47% | 68.91% |
| Balanced accuracy | 69.26% | 68.69% |
| ROC-AUC | 0.7657 | 0.7636 |
| Average precision (Denied) | 0.6098 | 0.6023 |
| Denied recall | 57.51% | 56.56% |
| Brier score ↓ | 0.1779 | 0.1793 |

For comparison, always predicting Certified gives 66.80% accuracy and 40.05% macro F1 on the holdout. The holdout macro F1 has a 95% row-bootstrap interval of 67.62–70.19%, conditional on the fitted model.

The holdout was used in the original notebook study, so it is not independent external or temporal validation. Subgroup differences alone do not establish fairness.

## Architecture

![EasyVisa Lab architecture](docs/architecture/system-overview.svg)

Training and research run offline. The API loads a verified, explicitly pinned model from the cache or S3; it does not train models or access MongoDB during inference.

[Component diagrams and implementation](docs/architecture/README.md) · [Docker and CI](docs/deployment.md)

## Dataset and research

[Exploratory data analysis notebook](notebook/1_EDA_US_visa.ipynb) · [Model development notebook](notebook/2_Feature_Engineering_and_Model_Training.ipynb)

The [EasyVisa dataset (moro23, Kaggle)](https://www.kaggle.com/datasets/moro23/easyvisa-dataset) contains 25,480 historical records labeled Certified or Denied. CSV and MongoDB ingestion share the same dataset fingerprint and frozen case-level split.

| Partition | Records | Share |
| --- | ---: | ---: |
| Training | 15,288 | 60% |
| Validation | 5,096 | 20% |
| Holdout | 5,096 | 20% |

Preprocessing is fitted within each training fold. Validation and holdout are not resampled. Case ID and continent are excluded from model inputs; continent is retained for aggregate auditing.

The repeated CV study compares 12 recipes across three seeds and three stratified folds (108 fit tasks). Nested CV evaluates model, calibration and threshold selection. Both studies use only the training partition.

CatBoost led repeated CV by average precision (0.6198), followed by unweighted Random Forest (0.6171). In nested CV, tuned Random Forest scored 0.6111 AP against 0.6096 for the frozen reference. These small differences did not justify replacing the registered model.

| Research report | Reproduction command |
| --- | --- |
| [Repeated CV](reports/research/comparison_report.json) | `python -m scripts.compare_models` |
| [Nested CV](reports/research/nested_report.json) | `python -m scripts.tune_models --comparison-report "<comparison-output-path>"` |
| [Fixed-model diagnostics](reports/research/diagnostics_report.json) | `python -m scripts.analyze_frozen_model --version "<trusted-version>"` |

Diagnostics require the verified model in the local cache. The reports cover calibration, precision–recall and ROC curves, permutation importance, subgroup uncertainty and distribution sensitivity. These commands do not promote a model.

## Run locally

Use Python 3.12 and install the research dependencies in a virtual environment:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Download the original dataset and place it at `notebook/EasyVisa.csv`. It must match the frozen split manifest.

```powershell
python -m scripts.check_data_pipeline --source csv
python -m scripts.train_candidate --source csv --evaluate-holdout
```

For MongoDB ingestion, set `MONGODB_URL` locally and use `--source mongo`. Do not commit database credentials or exports.

Register and fetch the completed run locally. Replace the placeholders with the run directory and full version printed by the commands.

```powershell
python -m scripts.model_registry register --run "artifact/experiments/<run-id>"
$env:USVISA_MODEL_VERSION = "<registered-version>"
python -m scripts.model_registry fetch --version $env:USVISA_MODEL_VERSION
$env:USVISA_MODEL_BACKEND = "cache"
python -m uvicorn us_visa.api.main:app --host 127.0.0.1 --port 8081
```

Dashboard: http://127.0.0.1:8081 · API documentation: http://127.0.0.1:8081/docs

A reproduced model may have a different artifact version. The full research dashboard requires the model version recorded in the diagnostics report. For Docker and authorized S3 access, see [deployment.md](docs/deployment.md).

## Tests

```powershell
python -m unittest discover -s tests -v
node tests/frontend_metrics.test.cjs
node tests/frontend_research.test.cjs
node tests/frontend_scenarios.test.cjs
```

[GitHub Actions](.github/workflows/ci.yml) runs Windows research tests, Linux serving tests and a Docker smoke test with a synthetic model fixture.

The initial project followed an instructor-guided US Visa MLOps course. EasyVisa Lab extends that work with the benchmark, registry and dashboard described here.

[License](LICENSE)
