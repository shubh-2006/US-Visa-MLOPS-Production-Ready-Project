# Architecture

EasyVisa Lab is an offline historical classification benchmark with a read-only FastAPI application. Training, research, artifact registration and inference are separate workflows.

## System overview

![EasyVisa Lab system architecture](system-overview.svg)

## Component diagrams

| Diagram | Implementation |
| --- | --- |
| [Data ingestion](data-ingestion.svg) | [data_ingestion.py](../../us_visa/components/data_ingestion.py), [dataset_contract.py](../../us_visa/utils/dataset_contract.py) |
| [Data validation](data-validation.svg) | [data_validation.py](../../us_visa/components/data_validation.py) |
| [Data transformation](data-transformation.svg) | [data_transformation.py](../../us_visa/components/data_transformation.py) |
| [Model training](model-training.svg) | [model_trainer.py](../../us_visa/components/model_trainer.py) |
| [Model evaluation](model-evaluation.svg) | [model_evaluation.py](../../us_visa/components/model_evaluation.py) |
| [Research protocol](research-protocol.svg) | [experiments/](../../us_visa/experiments/), [research reports](../../reports/research/) |
| [Model registry](model-registry.svg) | [registry/](../../us_visa/registry/), [model_registry.py CLI](../../scripts/model_registry.py) |
| [FastAPI startup](serving-startup.svg) | [model_service.py](../../us_visa/api/model_service.py), [research.py](../../us_visa/api/research.py) |
| [Serving requests](serving-requests.svg) | [main.py](../../us_visa/api/main.py), [schemas.py](../../us_visa/api/schemas.py), [frontend/](../../frontend/) |

Green denotes data, persisted artifacts or available model state; blue denotes configuration and contracts; amber denotes checks or decisions; red denotes failed operations. White/neutral boxes denote processing steps. Solid arrows show the main flow, while dashed arrows denote ancillary dependencies or separate operations.

## Configuration and artifacts

Configurations and artifact dataclasses live in [config_entity.py](../../us_visa/entity/config_entity.py) and [artifact_entity.py](../../us_visa/entity/artifact_entity.py). [TrainPipeline](../../us_visa/pipline/training_pipeline.py) orchestrates the local experiment. Each completed experiment writes a run summary under `artifact/experiments/<run-id>/`.

| Stage | Persisted outputs |
| --- | --- |
| Ingestion | `data_ingestion/feature_store/EasyVisa.csv`, `data_ingestion/ingested/{train,validation,test}.csv`, `ingestion_metadata.json` |
| Validation | `data_validation/quality_report.json` |
| Transformation | `data_transformation/feature_contract.json` |
| Training | `model_trainer/candidate.joblib`, `model_trainer/model_metadata.json` |
| Evaluation | `model_evaluation/evaluation_report.json`, root `run_summary.json` |
| Registry | `model-registry/v1/versions/<version>/` (three payloads and manifest) |
| Serving | `artifact/model_cache/<version>/` (verified payloads and manifest) |

The split manifest fixes 15,288 training, 5,096 validation and 5,096 historical holdout records. The registered model reproduces the frozen notebook recipe; the holdout was previously evaluated and is not independent temporal or external validation. Repeated and nested CV use only the training partition. Diagnostics use the fixed registered model; validation-only permutation, threshold and distribution sensitivity analyses do not modify it.

Registry registration does not change the benchmark pointer. Serving loads the explicitly pinned version, not the pointer or the legacy S3 object. Hash checks establish integrity; serialized model artifacts must still originate from a trusted workflow. No request triggers training.

## Editing the diagrams

The SVG files render directly on GitHub. Each has an editable Graphviz DOT source with the same basename. With Graphviz installed and `dot` on PATH, regenerate the SVG files from the repository root:

```powershell
Get-ChildItem docs/architecture/*.dot | ForEach-Object {
    dot -Tsvg $_.FullName -o (Join-Path $_.DirectoryName ($_.BaseName + ".svg"))
}
```

Graphviz versions and installed fonts can affect layout. Check the SVGs after editing.

The [course reference diagrams](../../flowcharts/) are retained separately. These diagrams describe the implemented benchmark, not an unverified deployment or monitoring architecture.
