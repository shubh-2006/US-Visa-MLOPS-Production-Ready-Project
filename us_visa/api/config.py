"""Runtime settings for the pinned educational model API."""

from dataclasses import dataclass
import os
from pathlib import Path

from us_visa.constants import MODEL_BUCKET_NAME, REGION_NAME


@dataclass(frozen=True)
class Settings:
    model_version: str | None = None
    backend: str = "cache"
    cache_dir: Path = Path("artifact/model_cache")
    registry_dir: Path = Path("artifact/registry")
    bucket: str = MODEL_BUCKET_NAME
    region: str = REGION_NAME

    @classmethod
    def from_env(cls):
        return cls(
            model_version=os.getenv("USVISA_MODEL_VERSION"),
            backend=os.getenv("USVISA_MODEL_BACKEND", "cache"),
            cache_dir=Path(os.getenv("USVISA_MODEL_CACHE", "artifact/model_cache")),
            registry_dir=Path(os.getenv("USVISA_REGISTRY_DIR", "artifact/registry")),
            bucket=os.getenv("USVISA_MODEL_BUCKET", MODEL_BUCKET_NAME),
            region=os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", REGION_NAME)),
        )
