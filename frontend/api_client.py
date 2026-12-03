import requests
from pydantic import ValidationError
from response_validation import ApiResponse

class ApiClientError(Exception):
    def __init__(self, code: str, message: str, retry_after: str | None = None):
        self.code = code 
        self.message = message 
        self.retry_after = retry_after
        super().__init__(message)


def request_prediction(api_url: str, token: str, payload: dict) -> ApiResponse:
    if not token: 
        raise ApiClientError("config", "Не настроен токен доступа")

    try: 
        responce = requests.post(
            f"{api_url.rstrip('/')}/api/v1/predict", 
            json=payload, 
            headers={"Authorization": f"Bearer {token}"},
            timeout=(3, 130),
        )
    except requests.Timeout as exc:
        raise ApiClientError("timeout", "Сервер не успел сформировать овтет вовремя") from exc
    except requests.ConnectionError as exc:
        raise ApiClientError("connection", "Сервер API недоступен") from exc 
    except requests.RequestException as exc:    
        raise ApiClientError("network", "Ошибка сетевого обмена") from exc

    message = {
        401: "Учетные данные не приняты (неверный или отсутствующий токен)", 
        403: "У ваше роли нет прав на выполение запросов",
        422: "Сервер отклонил входные данные", 
        429: "Лимит обращений исчерпан",
        503: "Сервис инференса временно не готов",
    }

    if responce.status_code != 200: 
        retry = responce.headers.get("Retry-After") if responce.status_code == 429 else None 
        err_text = message.get(
            responce.status_code,
            "Ошибка сервера" if responce.status_code >= 500 else "Неожиданный ответ сервиса"
        )
        raise ApiClientError(str(responce.status_code), err_text, retry_after=retry)

    else:
        try: 
            result = ApiResponse.model_validate(responce.json())
        except (ValueError, ValidationError, TypeError) as exc:
            raise ApiClientError("contract", "Ответ сервера не соответсвует контракту") from exc

        if result.item_id != payload["item_id"]:
            raise ApiClientError("contract", "Ответ относиться к другому идентификатору обращения")

        return result

def check_server_ready(api_url: str) -> tuple[bool, str]:
    try:
        r = requests.get(f"{api_url.rstrip('/')}/ready", timeout=2) 
        if r.status_code == 200:
            return (True, "API и Qdrant готовы")
        else:
            return (False, f"Сервис не готов (HTTP {r.status_code})")
    except requests.RequestException:
        return (False, "Сервер API недоступен")