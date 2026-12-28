FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    USVISA_MODEL_BACKEND=cache \
    USVISA_MODEL_CACHE=/app/artifact/model_cache

WORKDIR /app

COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-serving.txt \
    && python -m pip check \
    && mkdir -p /app/artifact/model_cache \
    && chown -R 10001:10001 /app/artifact

COPY us_visa/__init__.py /app/us_visa/
COPY us_visa/api/*.py /app/us_visa/api/
COPY us_visa/constants/__init__.py /app/us_visa/constants/
COPY us_visa/components/__init__.py us_visa/components/data_transformation.py us_visa/components/model_trainer.py /app/us_visa/components/
COPY us_visa/entity/__init__.py us_visa/entity/artifact_entity.py /app/us_visa/entity/
COPY us_visa/registry/*.py /app/us_visa/registry/
COPY us_visa/utils/__init__.py us_visa/utils/dataset_contract.py /app/us_visa/utils/
COPY config/split_manifest.json /app/config/
COPY frontend/index.html frontend/style.css frontend/app.js /app/frontend/
COPY reports/research/manifest.json reports/research/comparison_report.json reports/research/nested_report.json reports/research/diagnostics_report.json /app/reports/research/

USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/ready', timeout=3).close()"]

CMD ["python", "-m", "uvicorn", "us_visa.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
