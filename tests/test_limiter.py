import pytest
from fastapi import HTTPException
from app.api.limiter import MemoryRateLimiter
 
def test_expired_window():
    now = [0.0]
    limiter = MemoryRateLimiter(limit=2, window_seconds=60, clock=lambda: now[0])
    limiter.check("client_a")
    limiter.check("client_a")
    with pytest.raises(HTTPException) as exc:
        limiter.check("client_a")
    assert exc.value.status_code == 429
    assert int(exc.value.headers["Retry-After"]) >= 1
    
    now[0] = 60.0
    limiter.check("client_a")
 
