from datetime import datetime
from typing import Literal, Optional, List 
from uuid import UUID 
from pydantic import BaseModel, ConfigDict, Field, model_validator

class DocumentSource(BaseModel):
    document_name: str
    page_number: Optional[int] = None
    chunk_id: str

class Prediction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    relevance_score: float | None 
    decision: Literal["answered", "manual_check"]
    threshold_used: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_score(self):
        x = self.relevance_score

        if x is not None: 
            if not(0.0 <= x <= 1.0):
                raise ValueError("relevanse_score не находиться в диапозоне")

        return self 


class Metadata(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_version: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    timestamp_utc: datetime
    source: Literal["qdrant_ollama", "qdrant_only", "fallback_tfidf", "fallback_heuristic"]
    degraded: bool 


class ApiResponse(BaseModel):
    trace_id: UUID 
    item_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    prediction: Prediction
    metadata: Metadata
    sources: List[DocumentSource] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_consistency(self): 
        m = self.metadata
        p = self.prediction

        if m.source == "fallback_heuristic" and p.relevance_score is not None: 
            raise ValueError("Эвристика не имет право выдавать число!")
        elif m.source != "qdrant_ollama" and not m.degraded:
            raise ValueError("Любой резервный режим обязан иметь degraded=True")
        elif m.timestamp_utc.tzinfo is None: 
            raise ValueError("Время обязано иметь часовой пояс UTC")
        
        return self 