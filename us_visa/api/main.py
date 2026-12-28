"""FastAPI service for the frozen historical benchmark; no web-triggered training."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from us_visa.api.config import Settings
from us_visa.api.model_service import ModelBusy, StartupError, load_model_service
from us_visa.api.research import ResearchUnavailable, load_research
from us_visa.api.schemas import (
    PURPOSE, ErrorResponse, HealthResponse, ModelInfoResponse, PredictionRequest,
    PredictionResponse, ReadinessResponse,
)

logger = logging.getLogger(__name__)
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def create_app(settings=None, loader=load_model_service):
    @asynccontextmanager
    async def lifespan(application):
        active_settings = settings or Settings.from_env()
        application.state.service = None
        application.state.reason = None
        application.state.research = None
        try:
            application.state.service = await run_in_threadpool(loader, active_settings)
            logger.info("Pinned benchmark model loaded.")
        except StartupError as exc:
            application.state.reason = str(exc)
            logger.error("Benchmark startup not ready: %s", exc)
        except Exception as exc:
            # Provider/credential exceptions may contain sensitive diagnostics.
            application.state.reason = "Model startup failed. Check artifact access and configuration."
            logger.error("Benchmark startup failed (%s).", type(exc).__name__)
        if application.state.service is not None:
            try:
                application.state.research = await run_in_threadpool(load_research, application.state.service)
            except ResearchUnavailable:
                logger.info("Research snapshot unavailable for the loaded model.")
        yield
        application.state.service = None
        application.state.research = None

    application = FastAPI(
        title="EasyVisa Historical Benchmark API",
        version="1.0.0",
        description=PURPOSE,
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request, error):
        # Keep FastAPI's error shape without echoing input values or non-finite JSON.
        details = [{"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
                   for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    def require_model():
        service = getattr(application.state, "service", None)
        if service is None:
            raise HTTPException(status_code=503, detail="Benchmark model is not ready.")
        return service

    application.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="frontend-assets")

    @application.get("/", include_in_schema=False)
    def root():
        return FileResponse(FRONTEND_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @application.get("/health", response_model=HealthResponse, tags=["Status"])
    def health():
        return {"status": "ok"}

    @application.get("/ready", response_model=ReadinessResponse, tags=["Status"],
                     responses={503: {"model": ReadinessResponse}})
    def ready(response: Response):
        service = getattr(application.state, "service", None)
        if service is None:
            response.status_code = 503
            return {"status": "not_ready", "reason": getattr(application.state, "reason", None)
                    or "Model has not been loaded."}
        return {"status": "ready", "model_version": service.version}

    @application.get("/api/model", response_model=ModelInfoResponse, tags=["Benchmark"],
                     responses={503: {"model": ErrorResponse}})
    def model_info():
        return require_model().model_info()

    @application.get("/api/research", tags=["Research"],
                     summary="Verified aggregate research for the pinned benchmark",
                     responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def research(response: Response):
        require_model()
        snapshot = getattr(application.state, "research", None)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="No verified research snapshot for this model version.")
        response.headers["Cache-Control"] = "no-store"
        return snapshot

    @application.post("/api/predict", response_model=PredictionResponse, tags=["Benchmark"],
                      summary="Simulate a hypothetical historical scenario",
                      responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def predict(request: PredictionRequest):
        service = require_model()
        data = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        try:
            return service.predict(data)
        except ModelBusy as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Benchmark inference failed (%s).", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Benchmark inference failed.") from exc

    return application


app = create_app()
