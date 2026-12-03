import time, uuid, json
from typing import Iterator
from datetime import datetime, timezone 
from app.api.schemas import DocumentSource, MetaData, PredictionData, PredictionRequest, PredictionResponse
from app.ml.inference import DocumentRetriever
from app.ml.generator import OllamaGenerator
from app.ml.preprocessing import clean_and_sanitize_text


class RAGPredictionService:
    def __init__(self, retriever: DocumentRetriever | None = None, generator: OllamaGenerator | None = None):
        self.retriever = retriever or DocumentRetriever()
        self.generator = generator or OllamaGenerator() 
        self.base_version = "hybrid-rag-v3"

    def predict(self, request: PredictionRequest, role: str = "client") -> PredictionResponse:
        start = time.perf_counter()

        clean_question = clean_and_sanitize_text(request.question)   # Убирает личную информацию (Почту и Номера телефонов)
        chunks, best_score = self.retriever.retrieve(clean_question, role=role) # Получаем чанки и лучшую точность

        # Порог зависит от того, какой движок сработал (Dense E5 vs Sparse TF-IDF)
        engine = chunks[0].source_engine if chunks else "fallback_heuristic"
        threshold = 0.82 if engine == "qdrant_dense" else 0.25

        if chunks and best_score >= threshold: # Найдены чанки с высокой точностью.
            llm_answer = self.generator.generate_answer(clean_question, [c.text for c in chunks])

            if llm_answer is not None: # Ollama Сгенерировала ответ
                answer_text = llm_answer
                final_source = "qdrant_ollama" if engine == "qdrant_dense" else engine 
                is_degraded = (engine != "qdrant_dense")
            else:                      # Ollama НЕ Сгеренировала ответ. Переход к регламенту
                answer_text = (
                    f"Согласно регламенту '{chunks[0].document_name}' (стр. {chunks[0].page_number}): {chunks[0].text}"
                )
                final_source = "qdrant_only" if engine == "qdrant_dense" else engine
                is_degraded = True
            
            decision = "answered"
            rel_score = None if final_source == "fallback_heuristic" else min(max(best_score, 0.0), 1.0)
            sources_list = [DocumentSource(document_name=c.document_name, page_number=c.page_number, chunk_id=c.chunk_id) for c in chunks]

        else: # НЕ Найдены чанки с высокой точностью.
            answer_text = (
                "Релевантная информация в базе регламентов не найдена. Запрос перенаправлен оператору."
            )
            final_source = engine
            is_degraded = (engine != "qdrant_dense")
            decision = "manual_check"
            rel_score = None
            sources_list = []
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return PredictionResponse(
            trace_id = str(uuid.uuid4()), 
            item_id=request.item_id,
            answer=answer_text,
            prediction=PredictionData(
                relevance_score=rel_score,
                decision=decision,
                threshold_used=threshold,
            ),
            metadata=MetaData(
                model_version=self.base_version,
                latency_ms=latency_ms,
                timestamp_utc=datetime.now(timezone.utc),
                source=final_source,
                degraded=is_degraded,
            ),
            sources=sources_list,
        )

    def stream_predict(self, request: PredictionRequest, role: str = "client") -> Iterator[str]:
        start = time.perf_counter() 

        clean_question = clean_and_sanitize_text(request.question)
        chunks, best_score = self.retriever.retrieve(clean_question, role=role)

        engine = chunks[0].source_engine if chunks else "fallback_heuristic"
        threshold = 0.82 if engine == "qdrant_dense" else 0.25
        found = bool(chunks and best_score >= threshold)

        decision = "answered" if found else "manual_check"
        rel_score = None if (not found or engine == "fallback_heuristic") else min(max(best_score, 0.0), 1.0)
        sources_data = [{"document_name": c.document_name, 
                        "page_number": c.page_number, 
                        "chunk_id": c.chunk_id} 
                        for c in (chunks if found else [])]

        meta_event = {
            "type": "meta",
            "trace_id": str(uuid.uuid4()),
            "item_id": request.item_id,
            "relevance_score": rel_score,
            "decision": decision,
            "source": "qdrant_ollama" if (found and engine == "qdrant_dense") else engine,
            "degraded": engine != "qdrant_dense",
            "model_version": self.base_version,
            "sources": sources_data,
        }
        yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"

        if found:
            got_tokens = False
            for token_text in self.generator.stream_answer(clean_question, [c.text for c in chunks]):
                got_tokens = True
                yield f"data: {json.dumps({'type': 'token', 'text': token_text}, ensure_ascii=False)}\n\n"

            # Если Ollama выключена или не ответила — честный Fallback на прямую цитату!
            if not got_tokens:
                fallback_text = f"Согласно регламенту '{chunks[0].document_name}' (стр. {chunks[0].page_number}): {chunks[0].text}"
                yield f"data: {json.dumps({'type': 'token', 'text': fallback_text}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'degraded', 'source': 'qdrant_only' if engine == 'qdrant_dense' else engine})}\n\n"
        else:
            msg = "Релевантная информация в базе регламентов не найдена. Запрос перенаправлен оператору."
            yield f"data: {json.dumps({'type': 'token', 'text': msg}, ensure_ascii=False)}\n\n"

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        yield f"data: {json.dumps({'type': 'done', 'latency_ms': latency_ms})}\n\n"

