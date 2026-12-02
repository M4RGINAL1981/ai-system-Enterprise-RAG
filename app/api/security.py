from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi import HTTPException, Security
from dataclasses import dataclass 
import os, secrets

bearer = HTTPBearer(auto_error=False)

@dataclass(frozen=True)
class Client: 
    client_id: str 
    role: str 
    can_predict: bool = True 

def verify_token(credentials: HTTPAuthorizationCredentials | None = Security(bearer)) -> Client:
    client_token = os.getenv("APP_CLIENT_TOKEN", "")
    staff_token = os.getenv("APP_STAFF_TOKEN", "")
    readonly_token = os.getenv("APP_READONLY_TOKEN", "")

    if not any([client_token, staff_token, readonly_token]):
        raise HTTPException(status_code=503, detail="Токены доступа не настроены на сервере")

    token = credentials.credentials if credentials else ""

    if token and staff_token and secrets.compare_digest(token, staff_token):
        return Client(client_id="bcs_staff", role="staff", can_predict=True)
    elif token and client_token and secrets.compare_digest(token, client_token):
        return Client(client_id="bcs_client", role="client", can_predict=True)
    elif token and readonly_token and secrets.compare_digest(token, readonly_token):
        return Client(client_id="bcs_auditor", role="client", can_predict=False)
    else:
        raise HTTPException(status_code=401, detail="Недействительный или отсутствующий токен", headers={"WWW-Authenticate": "Bearer"})

def require_predict(client: Client = Security(verify_token)):
    if not client.can_predict:
        raise HTTPException(status_code=403, detail="У вашей роли нет прав на выполенение инференса")
    return client
