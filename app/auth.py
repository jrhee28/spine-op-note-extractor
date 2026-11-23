"""Access codes and sessions.

A tester signs in with an access code. Codes are stored as an HMAC of the code, never in the clear.
A session is a signed cookie holding the code's id and an expiry time.
"""

import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from . import store
from .config import settings

COOKIE = "spine_session"
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # no 0/O, 1/I
LOGIN_TRIES, LOGIN_WINDOW = 10, 600             # per address: 10 tries per 10 minutes
_tries = defaultdict(deque)


def normalize(code: str) -> str:
    return "".join(ch for ch in code.upper() if ch.isalnum())


def hash_code(code: str) -> str:
    return hmac.new(settings().secret.encode(), normalize(code).encode(), hashlib.sha256).hexdigest()


def new_code() -> str:
    pick = lambda n: "".join(secrets.choice(ALPHABET) for _ in range(n))
    return f"{pick(3)}-{pick(4)}"


def create_code(label: str, daily_cap: int = None, total_cap: int = None, code: str = None, is_admin: bool = False):
    """Create an access code. Returns (id, the code in the clear). The clear code is not kept."""
    s = settings()
    code = code or new_code()
    norm = normalize(code)
    hint = norm[:3] + "-" + "•" * max(len(norm) - 3, 4)
    code_id = store.add_code(hash_code(code), hint, label.strip()[:60] or "Tester",
                             daily_cap or s.daily_cap, total_cap or s.total_cap, is_admin)
    return code_id, code


def ensure_admin() -> None:
    """The ADMIN_CODE from the environment always works and opens the usage page."""
    s = settings()
    if not store.code_by_hash(hash_code(s.admin_code)):
        create_code("Admin", code=s.admin_code, is_admin=True)


def _sign(payload: str) -> str:
    return hmac.new(settings().secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]


def make_token(code_id: int) -> str:
    payload = f"{code_id}.{int(time.time()) + settings().session_hours * 3600}"
    return f"{payload}.{_sign(payload)}"


def read_token(token: str):
    try:
        code_id, expiry, sig = token.split(".")
        payload = f"{code_id}.{expiry}"
        if hmac.compare_digest(sig, _sign(payload)) and int(expiry) > time.time():
            return int(code_id)
    except (ValueError, AttributeError):
        pass
    return None


def allow_login_try(address: str) -> bool:
    q, t = _tries[address], time.time()
    while q and q[0] < t - LOGIN_WINDOW:
        q.popleft()
    if len(q) >= LOGIN_TRIES:
        return False
    q.append(t)
    return True


def login(code: str):
    """The access code row for a correct, active code; None otherwise."""
    if len(normalize(code)) < 6:
        return None
    row = store.code_by_hash(hash_code(code))
    return row if row and row["active"] else None


def current_user(request: Request) -> dict:
    """FastAPI dependency: the signed-in access code, or 401."""
    code_id = read_token(request.cookies.get(COOKIE, ""))
    row = store.code_by_id(code_id) if code_id else None
    if not row or not row["active"]:
        raise HTTPException(401, "Your session has ended. Enter your access code again.")
    return row


def current_admin(request: Request) -> dict:
    row = current_user(request)
    if not row["is_admin"]:
        raise HTTPException(403, "The usage page needs the admin code.")
    return row
