import math, pytest, requests, copy
from uuid import UUID
from api_client import ApiClientError, request_prediction

PAYLOAD = {"item_id": "UI_01",
           "question": "Как открыть счет депо физическому лицу?",
           "department_scope": "DEPOSITORY"}

VALID_BODY = {"trace_id": "205b7260-ff6b-4d39-bc8e-d2d75ec6b8b8",
            "item_id": "UI_01",
            "answer": """Для открытия счета депо физическим лицом-гражданином РФ необходимо предоставить следующие документы:

                    - Депозитарный договор;
                    - Поручение инициатора операции (Приложение № П-01);
                    - Анкету клиента — физического лица (Приложение № А-01);
                    - Документ, удостоверяющий личность (паспорт гражданина Российской Федерации).

                    В случае, если интересы физического лица представляет доверенное лицо (представитель), дополнительно предоставляются:

                    - Паспорт гражданина Российской Федерации;
                    - Доверенность или документ, выданный уполномоченным государственным органом или уполномоченным органом местного самоуправления, подтверждающий полномочия представителя. Доверенность, выданная физическим лицом, должна быть нотариально удостоверена.
                """,
            "prediction": {
                "relevance_score": 0.932,
                "decision": "answered",
                "threshold_used": 0.82
            },
            "metadata": {
                "model_version": "hybrid-rag-v3",
                "latency_ms": 21.2,
                "timestamp_utc": "2026-12-03T09:07:38.619891+00:00",
                "source": "qdrant_ollama",
                "degraded": False
            },
            "sources": [{
                            "document_name": "terms-of-depository-activity-180806.pdf",
                            "page_number": 37,
                            "chunk_id": "chunk_0241"
                        },
                        {
                            "document_name": "terms-of-depository-activity-180806.pdf",
                            "page_number": 40,
                            "chunk_id": "chunk_0257"
                        },
                        {
                            "document_name": "terms-of-depository-activity-180806.pdf",
                            "page_number": 37,
                            "chunk_id": "chunk_0242"
                        }]
}

class FakeResponse:
    def __init__(self, code: int = 200, body: dict | None = None, headers: dict = {}):
        self.status_code = code 
        self.body = body 
        self.headers = headers

    def json(self):
        return self.body 

# -------------


def test_success(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(body=VALID_BODY))
    res = request_prediction("http://test", "test-token", PAYLOAD)

    assert res.metadata.source == "qdrant_ollama" 
    assert res.prediction.decision == "answered"

def test_fallback_contract(monkeypatch):
    body = copy.deepcopy(VALID_BODY)
    body["metadata"]["source"] = "qdrant_only"
    body["metadata"]["degraded"] = True

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(body=body))
    res = request_prediction("http://test", "test-token", PAYLOAD)

    assert res.metadata.degraded is True 

@pytest.mark.parametrize("code", [401, 403, 429, 503])
def test_http_erros(monkeypatch, code):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(code, headers={"Retry-After": "12"}))

    with pytest.raises(ApiClientError) as exc:
        request_prediction("http://test", "test-token", PAYLOAD)
    assert exc.value.code == str(code)
    if code == 429:
        assert exc.value.retry_after == "12"

def test_timeout(monkeypatch):
    def raise_timeout(*a, **k) : raise requests.Timeout()

    monkeypatch.setattr(requests, "post", raise_timeout)

    with pytest.raises(ApiClientError) as exc:
        request_prediction("http://test", "test-token", PAYLOAD)
    assert exc.value.code == "timeout"


def test_broken_contract(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(body={"unexpected": True}))

    with pytest.raises(ApiClientError) as exc:
        request_prediction("http://test", "test-token", PAYLOAD)
    assert exc.value.code == "contract"

def test_nan_forbidden(monkeypatch):
    body = copy.deepcopy(VALID_BODY)
    body["prediction"]["relevance_score"] = math.nan

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(body=body))

    with pytest.raises(ApiClientError) as exc:
        request_prediction("http://test", "test-token", PAYLOAD)
    assert exc.value.code == "contract"

def test_mismatched_item_id(monkeypatch):
    body = copy.deepcopy(VALID_BODY)
    body["item_id"] = "ANOTHER_ID"

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(body=body))

    with pytest.raises(ApiClientError) as exc:
        request_prediction("http://test", "test-token", PAYLOAD)
    assert exc.value.code == "contract"

def test_missing_token():
    with pytest.raises(ApiClientError) as exc: 
        request_prediction("http://test", "", PAYLOAD)
    assert exc.value.code == "config"