import requests

HEADERS = {"Authorization": "Bearer client-secret-123"}


def test_container_health():
    res = requests.get("http://localhost:8000/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_container_ready():
    res = requests.get("http://localhost:8000/ready")
    assert res.status_code == 200
    assert res.json()["status"] == "ready"


def test_container_predict():
    payload = {
        "item_id": "TEST_01",
        "question": "Как открыть счет депо физическому лицу?",
    }
    res = requests.post("http://localhost:8000/api/v1/predict", json=payload, headers=HEADERS)
    assert res.status_code == 200
    data = res.json()

    assert data["prediction"]["decision"] == "answered"
    assert data["prediction"]["relevance_score"] >= 0.82
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["page_number"] == 37


def test_container_validation_error():
    payload = {
        "item_id": "TEST_01",
        "question": "Как?",
    }
    res = requests.post("http://localhost:8000/api/v1/predict", json=payload, headers=HEADERS)
    assert res.status_code == 422
