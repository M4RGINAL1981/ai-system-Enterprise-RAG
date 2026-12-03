from app.api.schemas import PredictionRequest, PredictionResponse
from app.services.prediction import RAGPredictionService
from prometheus_fastapi_instrumentator import Instrumentator
from fastapi.responses import StreamingResponse
import time, logging

from app.api.limiter import MemoryRateLimiter
from app.api.security import Client, require_predict

from app.core.logger import json_logger
logger = json_logger("rag_api")

# Docker
from contextlib import asynccontextmanager 
from fastapi import FastAPI, HTTPException, Depends, Security

MODEL_VERSION = "v0.1.0"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_service = None 
    app.state.limiter = MemoryRateLimiter(limit=60)

    try:
        app.state.rag_service = RAGPredictionService()
    except Exception:
        logger.exception("Ошибка инициализации RAGPredictionService")
    yield

def get_rag_service():
    if app.state.rag_service is None: 
        raise HTTPException(503, "Модель недоступна")
    return app.state.rag_service

def get_limiter():
    return app.state.limiter

def admitted_client(client: Client = Security(require_predict), limiter: MemoryRateLimiter = Depends(get_limiter)):
    limiter.check(client.client_id)
    return client

app = FastAPI(title="AI system Enterprise RAG", version=MODEL_VERSION, lifespan=lifespan)

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)

@app.get("/health", tags=["Monitoring"]) 
def health():
    return {"status": "ok"}

@app.get("/ready", tags=["Monitoring"])
def ready():
    if app.state.rag_service is None:
        raise HTTPException(503, "Модель не готова")
    else:
        return {"status": "ready", "model_loaded": True}

@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(
    req: PredictionRequest, 
    client: Client = Depends(admitted_client), 
    service: RAGPredictionService = Depends(get_rag_service)
):
    start = time.perf_counter()
    try:
        response = service.predict(req, role=client.role)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        rec = logger.makeRecord("rag_api", logging.INFO, "", 0, "inference", (), None)
        rec.extra_data = {
            "trace_id": response.trace_id,
            "client_id": client.client_id,
            "role": client.role,
            "source": response.metadata.source,
            "degraded": response.metadata.degraded,
            "latency_ms": latency_ms
        }
        logger.handle(rec)
        return response
    except Exception as exc:
        logger.error(f"Ошибка при обработке запроса {req.item_id}:{exc}")
        raise HTTPException(status_code=500, detail="Ошибка инференса") from exc

@app.post("/api/v1/predict/stream", tags=["Inference"])
def stream_predict(
    req: PredictionRequest, 
    client: Client = Depends(admitted_client), 
    service: RAGPredictionService = Depends(get_rag_service)
):
    return StreamingResponse(service.stream_predict(req, role=client.role), media_type="text/event-stream")

