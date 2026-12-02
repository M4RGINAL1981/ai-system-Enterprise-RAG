from fastapi.testclient import TestClient
from app.main import app


def test_fallback_when_qdrant_down(monkeypatch):
    monkeypatch.setenv("APP_CLIENT_TOKEN", "test_client")
    with TestClient(app) as client:
        retriever = app.state.rag_service.retriever
        orig_url = retriever.qdrant_url
        try:
            retriever.qdrant_url = "http://localhost:9999"
            retriever._qdrant_client = None

            res = client.post(
                "/api/v1/predict",
                json={"item_id": "FALLBACK_01", "question": "Какие документы нужны для открытия счета депо?"},
                headers={"Authorization": "Bearer test_client"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["metadata"]["source"] in ["fallback_tfidf", "fallback_heuristic"]
            assert data["metadata"]["degraded"] is True
            assert data["prediction"]["decision"] == "answered"
        finally:
            retriever.qdrant_url = orig_url
            retriever._qdrant_client = None
