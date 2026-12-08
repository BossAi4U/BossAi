"""
BOSS AI MODEL V8 — dashboard login (username + password)
Build By Ali Raja

The installer generates BOSS_ADMIN_USER (default "admin") and a random
BOSS_ADMIN_PASSWORD in .env. When both are set, the dashboard shows a login
page instead of asking for the raw API key, and a successful login sets a signed,
HttpOnly session cookie that is accepted by every authenticated endpoint.

The API key keeps working unchanged for scripts and OpenAI-style clients.

Design notes
  * Stateless: the cookie is `payload.hmac`. The signing secret is derived from
    the password and API keys, so changing either one logs everybody out.
  * Constant-time comparison for username and password.
  * Failed logins are throttled per client address (5 failures -> 5 minute lock).
  * Cookie is HttpOnly + SameSite=Strict, and Secure whenever the request came in
    over https (which is what a Cloudflare tunnel gives you).
  * Cookie-authenticated requests that change state must carry the custom header
    X-Requested-With, which a cross-site form cannot set (CSRF defence in depth).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from collections import defaultdict, deque

COOKIE_NAME = "boss_session"
SESSION_TTL_S = 12 * 3600
MAX_FAILS = 5
FAIL_WINDOW_S = 300
LOCK_S = 300
CSRF_HEADER = "x-requested-with"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _user() -> str:
    return os.environ.get("BOSS_ADMIN_USER", "admin").strip() or "admin"


def _password() -> str:
    return os.environ.get("BOSS_ADMIN_PASSWORD", "")


def enabled() -> bool:
    """Login is active only when a password has been configured."""
    return bool(_password())


def _secret() -> bytes:
    explicit = os.environ.get("BOSS_SESSION_SECRET", "")
    base = explicit or ("boss|" + _password() + "|" + os.environ.get("BOSS_API_KEYS", ""))
    return hashlib.sha256(base.encode("utf-8")).digest()


def _sign(payload: bytes) -> str:
    return hmac.new(_secret(), payload, hashlib.sha256).hexdigest()


def check_credentials(username: str, password: str) -> bool:
    if not enabled():
        return False
    # evaluate both so timing does not reveal which one was wrong
    u_ok = hmac.compare_digest(username.encode("utf-8"), _user().encode("utf-8"))
    p_ok = hmac.compare_digest(password.encode("utf-8"), _password().encode("utf-8"))
    return u_ok and p_ok


def make_token(username: str) -> str:
    payload = json.dumps({"u": username, "exp": int(time.time()) + SESSION_TTL_S},
                         separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii") + "." + _sign(payload)


def verify_token(token: str | None) -> str | None:
    """Returns the username for a valid, unexpired token, else None."""
    if not token or not enabled() or "." not in token:
        return None
    b64, sig = token.rsplit(".", 1)
    try:
        payload = base64.urlsafe_b64decode(b64.encode("ascii"))
    except Exception:
        return None
    if not hmac.compare_digest(sig, _sign(payload)):
        return None
    try:
        data = json.loads(payload)
    except Exception:
        return None
    if int(data.get("exp", 0)) < time.time():
        return None
    return str(data.get("u") or "") or None


def session_user(request) -> str | None:
    return verify_token(request.cookies.get(COOKIE_NAME))


def csrf_ok(request) -> bool:
    """Unsafe methods on a cookie session must carry the custom header."""
    if request.method in SAFE_METHODS:
        return True
    return bool(request.headers.get(CSRF_HEADER))


def is_https(request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "") or request.url.scheme
    return proto.split(",")[0].strip().lower() == "https"


def client_ip(request) -> str:
    # The server listens on 127.0.0.1 only, so the only thing that can set these
    # headers is the local Cloudflare tunnel process.
    ip = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "")
    ip = ip.split(",")[0].strip()
    if ip:
        return ip
    return request.client.host if request.client else "unknown"


class LoginThrottle:
    def __init__(self) -> None:
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._locked: dict[str, float] = {}

    def retry_after(self, ip: str) -> int:
        until = self._locked.get(ip, 0.0)
        now = time.time()
        if until > now:
            return int(until - now) + 1
        self._locked.pop(ip, None)
        return 0

    def fail(self, ip: str) -> None:
        now = time.time()
        q = self._fails[ip]
        q.append(now)
        while q and q[0] < now - FAIL_WINDOW_S:
            q.popleft()
        if len(q) >= MAX_FAILS:
            self._locked[ip] = now + LOCK_S
            q.clear()

    def ok(self, ip: str) -> None:
        self._fails.pop(ip, None)
        self._locked.pop(ip, None)


throttle = LoginThrottle()
