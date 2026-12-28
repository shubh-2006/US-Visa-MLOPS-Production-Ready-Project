# Running the benchmark

## Environments

Python 3.12 is required for the registered model. Dependency versions match the benchmark runtime and experiment environment.

| File | Purpose |
| --- | --- |
| `requirements-serving.txt` | FastAPI, calibrated model inference, S3 registry |
| `requirements.txt` | Serving dependencies, MongoDB ingestion, CatBoost and XGBoost studies |
| `requirements-notebooks.txt` | Research environment with Jupyter kernel and visualization libraries |

Install the research environment with `uv pip install -r requirements.txt`, or the notebook environment with `uv pip install -r requirements-notebooks.txt`, in an active Python 3.12 virtual environment. The datasets and model artifacts are not distributed with the serving image.

## Local Docker

Start Docker Desktop in Linux container mode. Fetch a trusted registered version into the local cache before running the container. From the repository root, in PowerShell:

```powershell
$version = "<full trusted registry version>"
.\.venv\Scripts\python.exe -m scripts.model_registry --backend s3 fetch --version $version
docker build -t easyvisa-lab:local .
$cache = (Resolve-Path artifact/model_cache).Path

docker run --rm -d --name easyvisa-lab -p 127.0.0.1:8082:8080 `
    --read-only --tmpfs /tmp:rw,nosuid,nodev,size=64m `
    --cap-drop=ALL --security-opt=no-new-privileges:true `
    --mount "type=bind,source=$cache,target=/app/artifact/model_cache,readonly" `
    -e "USVISA_MODEL_VERSION=$version" easyvisa-lab:local
```

When the model is ready, open [http://127.0.0.1:8082](http://127.0.0.1:8082).

```powershell
docker logs easyvisa-lab
.\.venv\Scripts\python.exe -m scripts.check_api --base-url http://127.0.0.1:8082
docker stop easyvisa-lab
```

The container runs without root privileges. It does not contain datasets, model weights, notebook tooling or credentials. The explicit version and read-only cache are supplied at runtime. The health check indicates model readiness; the `/health` endpoint reports process liveness separately.

For direct S3 loading, set `USVISA_MODEL_BACKEND=s3` and supply a trusted version, a writable cache and read-only AWS credentials through the normal credential chain. Do not bake credentials into the image. MongoDB is consumed by the offline data ingestion pipeline, not the serving container.

The Python base image tracks Python 3.12 patch updates; an immutable image digest should be recorded for a deployed release.

## Continuous integration

GitHub Actions runs the Python and JavaScript tests. Windows installs the full research dependencies and requires both boosting libraries; Linux checks the serving environment and skips only the optional boosting tests. The container job builds the serving image and exercises readiness, inference, input validation, static assets and the missing-research state using a temporary synthetic fixture. It does not contact MongoDB or S3, retrain the registered benchmark, change its model pointer, publish an image or deploy a service.

The actual registered benchmark remains a separate, locally verified artifact. Release publication or cloud deployment requires its own reviewed configuration.
