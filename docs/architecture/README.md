# Architecture

![System architecture](system-overview.svg)

## Component diagrams

| Diagram | Implementation |
| --- | --- |
| [Data ingestion](data-ingestion.svg) | [data_ingestion.py](../../us_visa/components/data_ingestion.py), [dataset_contract.py](../../us_visa/utils/dataset_contract.py) |
| [Data validation](data-validation.svg) | [data_validation.py](../../us_visa/components/data_validation.py) |
| [Data transformation](data-transformation.svg) | [data_transformation.py](../../us_visa/components/data_transformation.py) |
| [Model training](model-training.svg) | [model_trainer.py](../../us_visa/components/model_trainer.py) |
| [Model evaluation](model-evaluation.svg) | [model_evaluation.py](../../us_visa/components/model_evaluation.py) |
| [Research protocol](research-protocol.svg) | [experiments/](../../us_visa/experiments/), [reports/](../../reports/research/) |
| [Model registry](model-registry.svg) | [registry/](../../us_visa/registry/), [registry CLI](../../scripts/model_registry.py) |
| [FastAPI startup](serving-startup.svg) | [model_service.py](../../us_visa/api/model_service.py), [research.py](../../us_visa/api/research.py) |
| [Serving requests](serving-requests.svg) | [main.py](../../us_visa/api/main.py), [schemas.py](../../us_visa/api/schemas.py) |

Green represents data or available results, blue represents configuration or selection, amber represents decisions or calibration folds, and red represents failure states. Dashed arrows represent optional inputs or separate operations.

## Pipeline contracts

[TrainPipeline](../../us_visa/pipline/training_pipeline.py) orchestrates each local experiment using shared [config](../../us_visa/entity/config_entity.py) and [artifact](../../us_visa/entity/artifact_entity.py) entities.

| Stage | Outputs |
| --- | --- |
| Ingestion | Source snapshot, three partition CSVs, ingestion metadata |
| Validation | `quality_report.json` |
| Transformation | Raw split paths, `feature_contract.json` |
| Training | `candidate.joblib`, `model_metadata.json` |
| Evaluation | `evaluation_report.json`, `run_summary.json` |
| Registry | Three payloads and a version manifest |
| Research | Comparison, nested CV and diagnostics reports with checksums |

- The split manifest fixes partition membership and the canonical dataset fingerprint. Non-positive employee counts are retained as quality warnings and imputed from training-fold statistics. Temporal drift is not measured from random splits of a single historical dataset.
- Transformation records the feature contract; the trainer fits preprocessing inside the calibration folds. Validation and holdout remain unresampled.
- Nested CV reserves 80% of each outer-fit split for development, 10% for calibration and 10% for method/threshold selection. The frozen reference uses all outer-fit rows and the same outer-score folds.
- Registration requires a completed run with explicit holdout evaluation. The manifest is written last. Promotion and rollback use a conditional pointer update; serving uses the explicitly configured version, not that pointer.
- FastAPI verifies artifact integrity and runtime compatibility before deserialization. Research reports must match the loaded model, dataset and evaluation. Missing research leaves inference available; `/api/research` returns 404. Liveness (`/health`) is independent of model readiness (`/ready`). Inference slots are released even on failure.

## Diagram sources

Each SVG has a matching Graphviz DOT source. Regenerate the diagrams from the repository root:

```powershell
Get-ChildItem docs/architecture/*.dot | ForEach-Object {
    dot -Tsvg $_.FullName -o (Join-Path $_.DirectoryName ($_.BaseName + ".svg"))
}
```

[Course reference diagrams](../../flowcharts/) are retained separately.
