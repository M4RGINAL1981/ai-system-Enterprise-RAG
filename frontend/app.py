import os
from datetime import datetime, timezone
from time import perf_counter
import pandas as pd
import streamlit as st

from storage import clear_history, init_db, load_history, save_record, update_review
from api_client import ApiClientError, check_server_ready, stream_prediction
from response_validation import ApiResponse, DocumentSource, Metadata, Prediction

init_db()

st.set_page_config(page_title="Enterprise RAG — Регламент БКС Банка", layout="centered")
st.title("Enterprise RAG — Регламент БКС Банка")
st.caption("Учебная система. Не используется для автоматического управления.")
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_record_id", None)

with st.sidebar:
    api_url = os.getenv("API_URL", "http://127.0.0.1:8000")
    is_ready, status_text = check_server_ready(api_url)

    if is_ready:
        st.success(f"🟢 {status_text}")
    else:
        st.error(f"🔴 {status_text}")

    role_tokens = {
        "Клиент (стр. 1–89)": os.getenv("APP_CLIENT_TOKEN") or os.getenv("API_TOKEN", ""),
        "Сотрудник депозитария (все 172 стр.)": os.getenv("APP_STAFF_TOKEN", ""),
        "Наблюдатель (тест 403 Forbidden)": os.getenv("APP_READONLY_TOKEN", ""),
    }
    selected_role = st.selectbox("Роль доступа (RBAC)", list(role_tokens.keys()))
    token = role_tokens[selected_role]

with st.form("rag_query_form"):
    item_id = st.text_input("Идентификатор сессии", value="UI_SESSION_01")
    departament = st.selectbox("Подразделение", ["DEPOSITORY", "CLIENT_SUPPORT", "COMPLIANCE"])
    question = st.text_area(
        "Вопрос по регламенту (от 5 до 1000 символов)",
        value="Какие документы нужны физическому лицу для открытия счёта депо?",
    )
    submitted = st.form_submit_button("Получить ответ")

streamed_now = False

if submitted:
    st.session_state["last_result"] = None
    if not (len(item_id.strip()) != 0 and len(question.strip()) >= 5):
        st.error("Укажите идентификатор и вопрос длиной не менее 5 символов.")
    else:
        payload = {
            "item_id": item_id.strip(),
            "question": question.strip(),
            "department_scope": departament,
        }
        row = {
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "role": selected_role,
            "item_id": payload["item_id"],
            "department": departament,
            "question": payload["question"],
            "operator_review": "Не проверялось",
        }

        started = perf_counter()
        stream_box = {}

        try:
            st.markdown("### Ответ ассистента")
            full_answer = st.write_stream(stream_prediction(api_url, token, payload, stream_box))
            streamed_now = True
        except ApiClientError as exc:
            st.error(exc.message)
            st.warning("Результат по этому обращению не сформирован.")
            if exc.retry_after:
                st.info(f"Рекомендация сервера Retry-After: {exc.retry_after} сек.")
            row.update(status="error", error_code=exc.code)
        else:
            meta = stream_box["meta"]
            result = ApiResponse(
                trace_id=meta["trace_id"],
                item_id=meta["item_id"],
                answer=str(full_answer),
                prediction=Prediction(
                    relevance_score=meta["relevance_score"],
                    decision=meta["decision"],
                    threshold_used=0.82 if meta["source"] in ["qdrant_ollama", "qdrant_only"] else 0.25,
                ),
                metadata=Metadata(
                    model_version=meta["model_version"],
                    latency_ms=stream_box.get("latency_ms", 0.0),
                    timestamp_utc=datetime.now(timezone.utc),
                    source=meta["source"],
                    degraded=meta["degraded"],
                ),
                sources=[DocumentSource(**s) for s in meta.get("sources", [])],
            )
            st.session_state["last_result"] = result
            row.update(
                status="degraded" if result.metadata.degraded else "success",
                score=result.prediction.relevance_score,
                decision=result.prediction.decision,
                source=result.metadata.source,
                model_version=result.metadata.model_version,
                trace_id=str(result.trace_id),
                server_ms=result.metadata.latency_ms,
            )
        finally:
            row["client_ms"] = round((perf_counter() - started) * 1000, 2)
            st.session_state["last_record_id"] = save_record(row)
            st.session_state["history"] = (st.session_state["history"] + [row])[-100:]

result = st.session_state["last_result"]
if result is not None:
    if result.metadata.degraded:
        st.warning(f"Работа в резервном режиме ({result.metadata.source}).")
    elif result.prediction.decision == "manual_check":
        st.warning("Уверенность ниже порога. Запрос перенаправлен оператору.")
    else:
        st.success("Ответ сформирован на основе верифицированных разделов регламента.")

    if not streamed_now:
        st.markdown("### Ответ ассистента")
        st.write(result.answer)

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Релевантность",
        f"{result.prediction.relevance_score:.3f}" if result.prediction.relevance_score is not None else "Н/Д",
    )
    col2.metric("Решение", result.prediction.decision)
    col3.metric("Источник", result.metadata.source)

    if result.sources:
        with st.expander("Подтвержденные первоисточники"):
            for src in result.sources:
                st.write(f"- **{src.document_name}**, стр. **{src.page_number}** (`{src.chunk_id}`)")

    b1, b2, b3 = st.columns(3)
    review_choice = None
    if b1.button("✅ Верно"):
        review_choice = "Проверено (Верно)"
    elif b2.button("⚠️ На проверку"):
        review_choice = "Назначена проверка"
    elif b3.button("❌ Неверно"):
        review_choice = "Данные неверны"

    if review_choice:
        if st.session_state["history"]:
            st.session_state["history"][-1]["operator_review"] = review_choice
        if st.session_state["last_record_id"] is not None:
            update_review(st.session_state["last_record_id"], review_choice)
        st.toast(f"Отметка оператора сохранена в БД: {review_choice}")

    st.caption(
        f"Trace ID: `{result.trace_id}` | Версия: `{result.metadata.model_version}` | "
        f"Сервер: `{result.metadata.latency_ms} мс` | UTC: `{result.metadata.timestamp_utc.isoformat()}`"
    )

st.divider()
st.subheader("История обращений (SQLite)")
if st.button("Очистить историю"):
    clear_history()
    st.session_state["history"] = []

frame = load_history(100)
st.dataframe(frame, use_container_width=True)

if not frame.empty:
    st.download_button(
        "Скачать историю в CSV",
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="rag_session_history.csv",
        mime="text/csv",
    )
