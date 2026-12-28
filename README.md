# EasyVisa Lab

An end-to-end machine learning study of historical visa case outcomes, from dataset validation and model comparison to calibrated classification, artifact registration and an interactive FastAPI dashboard.

The project is a retrospective benchmark, not an immigration eligibility or decision system.

## Architecture

![EasyVisa Lab architecture](docs/architecture/system-overview.svg)

[Component diagrams and implementation](docs/architecture/README.md) · [Docker and CI](docs/deployment.md)

## Dataset and methodology

The [EasyVisa dataset (moro23, Kaggle)](https://www.kaggle.com/datasets/moro23/easyvisa-dataset) contains 25,480 historical records with two labels: Certified and Denied. The split manifest preserves the original case IDs and dataset fingerprint across CSV and MongoDB ingestion.

| Partition | Records | Share |
| --- | ---: | ---: |
| Training | 15,288 | 60% |
| Validation | 5,096 | 20% |
| Holdout | 5,096 | 20% |

The registered model uses a class-weighted Random Forest (100 trees, maximum depth 14, minimum leaf size 5) with three-fold sigmoid calibration and a fixed denied-score threshold of 0.40. Preprocessing is fitted within each training fold; neither validation nor holdout is resampled. Case ID and continent are excluded from model inputs, with continent retained for aggregate auditing.

The ML study compares 12 recipes across three seeds and three stratified folds (108 fit tasks), then uses nested cross-validation to evaluate hyperparameter, calibration and threshold selection. Both studies are restricted to the training partition.

## Results

Registered model performance on the original validation and holdout partitions:

| Metric | Validation | Holdout |
| --- | ---: | ---: |
| Accuracy | 73.21% | 72.76% |
| Macro F1 | 69.47% | 68.91% |
| Balanced accuracy | 69.26% | 68.69% |
| ROC-AUC | 0.7657 | 0.7636 |
| Average precision (Denied) | 0.6098 | 0.6023 |
| Denied recall | 57.51% | 56.56% |
| Brier score ↓ | 0.1779 | 0.1793 |

The always-Certified baseline achieves 66.80% accuracy and 40.05% macro F1 on the holdout. The model's holdout macro F1 has a conditional 95% row-bootstrap interval of 67.62–70.19%.

**Model comparison.** Native CatBoost led the repeated CV study by average precision (0.6198), followed by unweighted Random Forest (0.6171). In the nested study, tuned Random Forest scored 0.6111 AP against 0.6096 for the frozen reference. These small differences did not justify replacing the registered model.

The holdout was evaluated during the original notebook study; it is not an independent external or temporal test. Bootstrap intervals are conditional on the fitted model, and subgroup differences do not establish fairness.

## Run locally

Python 3.12 is required. Install the research dependencies in a virtual environment:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Place the original dataset at `notebook/EasyVisa.csv`. It must match the frozen split manifest.

```powershell
python -m scripts.check_data_pipeline --source csv
python -m scripts.train_candidate --source csv --evaluate-holdout
```

For MongoDB ingestion, set `MONGODB_URL` locally and use `--source mongo`. Do not commit credentials or database exports.

Register and fetch the completed run locally. Use the output directory and full version printed by the preceding commands:

```powershell
python -m scripts.model_registry register --run "artifact/experiments/<run-id>"
$env:USVISA_MODEL_VERSION = "<registered-version>"
python -m scripts.model_registry fetch --version $env:USVISA_MODEL_VERSION
$env:USVISA_MODEL_BACKEND = "cache"
python -m uvicorn us_visa.api.main:app --host 127.0.0.1 --port 8081
```

Dashboard: http://127.0.0.1:8081 · API documentation: http://127.0.0.1:8081/docs

A locally reproduced model may have a different artifact version. The complete research dashboard is available only with the matching registered version in the [diagnostics report](reports/research/diagnostics_report.json). Authorized S3 loading and container instructions are in [deployment.md](docs/deployment.md).

## Research

| Report | Reproduction command |
| --- | --- |
| [Repeated CV](reports/research/comparison_report.json) | `python -m scripts.compare_models` |
| [Nested CV](reports/research/nested_report.json) | `python -m scripts.tune_models --comparison-report "<comparison-output-path>"` |
| [Fixed-model diagnostics](reports/research/diagnostics_report.json) | `python -m scripts.analyze_frozen_model --version "<trusted-version>"` |

The diagnostic run requires the verified model in the local cache. Reports include probability calibration, precision–recall and ROC curves, permutation importance, subgroup uncertainty and distribution sensitivity. These commands do not promote a model.

## Tests

```powershell
python -m unittest discover -s tests -v
node tests/frontend_metrics.test.cjs
node tests/frontend_research.test.cjs
node tests/frontend_scenarios.test.cjs
```

The [CI workflow](.github/workflows/ci.yml) defines Windows research tests, Linux serving tests and a Docker smoke test with a synthetic model fixture.

[License](LICENSE)
