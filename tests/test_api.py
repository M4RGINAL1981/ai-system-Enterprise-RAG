import pytest
from fastapi.testclient import TestClient
from app.main import app, get_rag_service, get_limiter
from app.api.limiter import MemoryRateLimiter
from tests.test_component import MockGenerator, MockRetriever
from app.services.prediction import RAGPredictionService

@pytest.fixture 
def client(monkeypatch):
    monkeypatch.setenv("APP_CLIENT_TOKEN", "test_client")
    monkeypatch.setenv("APP_READONLY_TOKEN", "test-readonly")
    
    limiter = MemoryRateLimiter(limit=3)
    fake_service = RAGPredictionService(retriever=MockRetriever(), generator=MockGenerator())

    app.dependency_overrides[get_rag_service] = lambda: fake_service
    app.dependency_overrides[get_limiter] = lambda: limiter

    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()

def test_predict_success(client):
    payload = {"item_id": "TEST_01", "question": "Как открыть счет депо физическому лицу?"}
    res = client.post("/api/v1/predict", json=payload, headers={"Authorization": "Bearer test_client"})
    assert res.status_code == 200
        
    data = res.json()
    assert "trace_id" in data
    assert data["metadata"]["source"] == "qdrant_ollama"
    assert data["prediction"]["decision"] == "answered"

def test_validate_error(client):
    payload = {"item_id": "TEST_02", "question": "Как?"}
    res = client.post("/api/v1/predict", json=payload, headers={"Authorization": "Bearer test_client"})
    assert res.status_code == 422 

# ------------------------------

def test_unauthorized_401(client):
    payload = {"item_id": "TEST_03", "question": "Как открыть счет депо физическому лицу?"}
    res = client.post("/api/v1/predict", json=payload)
    assert res.headers["www-authenticate"] == "Bearer"
    assert res.status_code == 401
    
def test_forbidden_403(client):
    payload = {"item_id": "TEST_04", "question": "Как открыть счет депо физическому лицу?"}
    res = client.post("/api/v1/predict", json=payload, headers={"Authorization": "Bearer test-readonly"})
    assert res.status_code == 403

def test_rate_limit_429(client):
    payload = {"item_id": "TEST_05", "question": "Как открыть счет депо физическому лицу?"}
    for _ in range(3):
        client.post("/api/v1/predict", json=payload, headers={"Authorization": "Bearer test_client"})
    res = client.post("/api/v1/predict", json=payload, headers={"Authorization": "Bearer test_client"})
    assert res.status_code == 429


def test_ready_503(client):
    app.state.rag_service = None 
    res = client.get("/ready")
    assert res.status_code == 503