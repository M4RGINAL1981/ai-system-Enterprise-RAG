from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Literal
from datetime import datetime

class PredictionRequest(BaseModel):
    item_id: str = Field(description="Уникальный идентификатор объекта / транзакции / пользователя")
    question: str = Field(min_length=5, max_length=1000, description="Текстовый вопрос сотрудника по регламентам компании")
    department_scope: Optional[str] = Field(default=None, description="Код бизнес-отдела для фильтрации документов")
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "item_id": "DEMO_01",
                "question": "Какие документы нужны физическому лицу для открытия счета депо?",
                "department_scope": "DEPOSITORY"
            }
        }
    )


class DocumentSource(BaseModel):
    document_name: str = Field(description="Наименование файла-первоисточника контекста")
    page_number: Optional[int] = Field(default=None, description="Номер страницы в документе")
    chunk_id: str = Field(description="Уникальный идентификатор текстового фрагмента в векторной БД")


class PredictionData(BaseModel):
    relevance_score: float | None = Field(default=None, ge=0.0, le=1.0, description="Косинусное сходство лучшего фрагмента (None для эвристики)")
    decision: Literal["answered", "manual_check"] = Field(description="Вердикт: ответ сформирован или требуется проверка оператором")
    threshold_used: float = Field(ge=0.0, le=1.0, description="Порог уверенности для выбранного движка поиска")


class MetaData(BaseModel):
    model_version: str = Field(description="Семантическая версия гибридного пайплайна")
    latency_ms: float = Field(ge=0.0, description="Время обработки запроса на сервере, мс")
    timestamp_utc: datetime = Field(description="Метка времени формирования ответа в UTC")
    source: Literal["qdrant_ollama", "qdrant_only", "fallback_tfidf", "fallback_heuristic"] = Field(description="Использованный контур поиска и генерации")
    degraded: bool = Field(description="Флаг работы в резервном (деградированном) режиме")


class PredictionResponse(BaseModel):
    trace_id: str = Field(description="Сквозной идентификатор запроса (UUIDv4) для трассировки в логах")
    item_id: str = Field(description="Идентификатор сессии или обращения из запроса")
    answer: str = Field(description="Сгенерированный ответ LLM или выдержка из регламента")
    prediction: PredictionData = Field(description="Метрики уверенности и принятое решение")
    metadata: MetaData = Field(description="Технические метаданные выполнения и телеметрия")
    sources: List[DocumentSource] = Field(default_factory=list, description="Список подтвержденных фрагментов-первоисточников")
