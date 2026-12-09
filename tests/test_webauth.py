"""
Dashboard username/password login.

What could quietly go wrong:
  * the dashboard HTML being sent to someone who has not logged in
  * a wrong password (or a forged / tampered cookie) being accepted
  * brute-forcing being unlimited
  * a cross-site POST riding on the session cookie
  * the API key stopping working for scripts
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.mock_ollama import mock_ollama  # noqa: E402

H = {"X-Requested-With": "test"}


@pytest.fixture
def api(tmp_path):
    with mock_ollama() as (url, state):
        env = {
            "BOSS_HOME": str(tmp_path),
            "BOSS_CONFIG_DIR": str(tmp_path / "config"),
            "BOSS_OLLAMA_BASE_URL": url,
            "BOSS_API_KEYS": "testkey",
            "BOSS_ADMIN_USER": "admin",
            "BOSS_ADMIN_PASSWORD": "s3cret-Passw0rd",
            "BOSS_GPU_ENABLED": "false",
            "BOSS_LOGGING_LEVEL": "WARNING",
            "BOSS_MONITORING_METRICS_ENABLED": "false",
            "BOSS_ROUTER_STAGE2_ENABLED": "false",
        }
        shutil.copytree(ROOT / "config", tmp_path / "config")
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        for mod in [m for m in sys.modules if m.startswith("app")]:
            del sys.modules[mod]
        try:
            import app.main as main
            with TestClient(main.app) as client:
                yield client, main
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for mod in [m for m in sys.modules if m.startswith("app")]:
                del sys.modules[mod]


def login(client, user="admin", pw="s3cret-Passw0rd", headers=None):
    return client.post("/auth/login", json={"username": user, "password": pw},
                       headers=H if headers is None else headers)


def test_anonymous_gets_login_page_not_the_dashboard(api):
    client, _ = api
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert 'id="f"' in r.text and "Sign in" in r.text
    assert "dashboard.js" not in r.text          # the app itself is not sent
    assert "BOSS_SESSION" not in r.text


def test_api_rejects_anonymous(api):
    client, _ = api
    assert client.get("/v1/models").status_code == 401


def test_wrong_password_and_wrong_user_rejected(api):
    client, _ = api
    assert login(client, pw="nope").status_code == 401
    assert login(client, user="root").status_code == 401
    assert "boss_session" not in client.cookies


def test_login_then_dashboard_and_api_work(api):
    client, _ = api
    r = login(client)
    assert r.status_code == 200
    set_cookie = r.headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=strict" in set_cookie
    page = client.get("/dashboard")
    assert "BOSS_SESSION" in page.text and "dashboard.js" in page.text
    assert client.get("/v1/models").status_code == 200


def test_secure_flag_when_behind_https_tunnel(api):
    client, _ = api
    r = client.post("/auth/login", json={"username": "admin", "password": "s3cret-Passw0rd"},
                    headers={**H, "X-Forwarded-Proto": "https"})
    assert "secure" in r.headers["set-cookie"].lower()


def test_login_requires_custom_header(api):
    client, _ = api
    assert login(client, headers={}).status_code == 403


def test_cookie_post_without_csrf_header_is_refused(api):
    client, _ = api
    login(client)
    assert client.post("/v1/cache/clear").status_code == 403
    assert client.post("/v1/cache/clear", headers=H).status_code == 200


def test_tampered_cookie_rejected(api):
    client, _ = api
    login(client)
    tok = client.cookies.get("boss_session")
    client.cookies.set("boss_session", tok[:-3] + ("aaa" if not tok.endswith("aaa") else "bbb"))
    assert client.get("/v1/models").status_code == 401
    client.cookies.set("boss_session", "garbage")
    assert client.get("/v1/models").status_code == 401


def test_changing_password_invalidates_sessions(api):
    client, main = api
    login(client)
    assert client.get("/v1/models").status_code == 200
    os.environ["BOSS_ADMIN_PASSWORD"] = "a-different-password"
    assert client.get("/v1/models").status_code == 401


def test_logout_clears_session(api):
    client, _ = api
    login(client)
    assert client.post("/auth/logout", headers=H).status_code == 200
    client.cookies.clear()
    assert client.get("/v1/models").status_code == 401


def test_bruteforce_is_locked_out(api, monkeypatch):
    client, main = api

    async def no_sleep(_):  # keep the test fast
        return None
    monkeypatch.setattr(main.asyncio, "sleep", no_sleep)
    codes = [login(client, pw=f"bad{i}").status_code for i in range(6)]
    assert codes[:5] == [401] * 5
    assert codes[5] == 429
    # and even the right password is refused while locked
    assert login(client).status_code == 429


def test_api_key_still_works_without_a_session(api):
    client, _ = api
    assert client.get("/v1/models", headers={"X-API-Key": "testkey"}).status_code == 200
    assert client.get("/v1/models", headers={"X-API-Key": "wrong"}).status_code == 401


def test_without_admin_password_old_behaviour(tmp_path):
    """No BOSS_ADMIN_PASSWORD -> the API-key gate, and /auth/login is absent."""
    with mock_ollama() as (url, _):
        env = {"BOSS_HOME": str(tmp_path), "BOSS_CONFIG_DIR": str(tmp_path / "config"),
               "BOSS_OLLAMA_BASE_URL": url, "BOSS_API_KEYS": "testkey",
               "BOSS_GPU_ENABLED": "false", "BOSS_LOGGING_LEVEL": "WARNING",
               "BOSS_MONITORING_METRICS_ENABLED": "false"}
        shutil.copytree(ROOT / "config", tmp_path / "config")
        old = {k: os.environ.get(k) for k in [*env, "BOSS_ADMIN_PASSWORD"]}
        os.environ.update(env)
        os.environ.pop("BOSS_ADMIN_PASSWORD", None)
        for mod in [m for m in sys.modules if m.startswith("app")]:
            del sys.modules[mod]
        try:
            import app.main as main
            with TestClient(main.app) as client:
                assert 'id="gatekey"' in client.get("/dashboard").text
                assert client.post("/auth/login", json={}, headers=H).status_code == 404
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for mod in [m for m in sys.modules if m.startswith("app")]:
                del sys.modules[mod]


def test_root_redirects_to_dashboard(api):
    client, _ = api
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/dashboard"


def test_logged_in_dashboard_is_not_rate_limited(api):
    client, _ = api
    assert login(client).status_code == 200
    codes = [client.get("/v1/jobs", headers=H).status_code for _ in range(80)]
    assert 429 not in codes and set(codes) == {200}


def test_api_key_is_still_rate_limited(api):
    client, _ = api
    codes = [client.get("/v1/jobs", headers={"X-API-Key": "testkey"}).status_code
             for _ in range(40)]
    assert 429 in codes


def _wait_job(client, jid, timeout=15):
    import time as _t
    end = _t.time() + timeout
    while _t.time() < end:
        jobs = client.get("/v1/model-hub/jobs", headers=H).json()["jobs"]
        j = next((x for x in jobs if x["job_id"] == jid), None)
        if j and j["status"] in ("completed", "failed", "cancelled"):
            return j
        _t.sleep(0.2)
    raise AssertionError("job did not finish")


def test_ollama_pull_via_http_api_and_model_becomes_usable(api):
    client, main = api
    assert login(client).status_code == 200
    r = client.post("/v1/model-hub/install", json={"repo_id": "qwen3:4b", "method": "ollama"}, headers=H)
    assert r.status_code == 200, r.text
    j = _wait_job(client, r.json()["job_id"])
    assert j["status"] == "completed" and j["progress"] == 100
    names = [m.name if hasattr(m, "name") else m for m in main.engine.registry.models]
    assert any("qwen3:4b" in str(n) for n in names), names


def test_ollama_pull_error_is_reported(api):
    client, _ = api
    assert login(client).status_code == 200
    r = client.post("/v1/model-hub/install", json={"repo_id": "missing:1b", "method": "ollama"}, headers=H)
    j = _wait_job(client, r.json()["job_id"])
    assert j["status"] == "failed" and "does not exist" in j["error"]


def test_model_delete_runs_off_the_event_loop(api, monkeypatch):
    """Deleting a big model must not freeze the server: while it runs, the dashboard
    (and every Stop button) still has to answer."""
    import asyncio
    client, main = api
    assert login(client).status_code == 200
    folder = main.model_hub.store / "owner--big-model"
    folder.mkdir(parents=True)
    (folder / "weights.gguf").write_bytes(b"x")
    real, seen = main.model_hub.delete, {}

    def spy(model_id):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return real(model_id)

    monkeypatch.setattr(main.model_hub, "delete", spy)
    r = client.delete("/v1/model-hub/local/owner--big-model", headers=H)
    assert r.status_code == 200 and r.json() == {"deleted": "owner--big-model"}
    assert seen == {"on_loop": False}
    assert not folder.exists()
    assert client.delete("/v1/model-hub/local/owner--big-model", headers=H).status_code == 400


def test_chat_submit_and_poll(api):
    import time as _t
    client, _ = api
    assert login(client).status_code == 200
    r = client.post("/v1/collective/chat/submit", headers=H,
                    json={"messages": [{"role": "user", "content": "hello there"}], "mode": "standard"})
    assert r.status_code == 200, r.text
    tid = r.json()["task_id"]
    for _ in range(100):
        p = client.get(f"/v1/collective/chat/result/{tid}", headers=H).json()
        if p["done"]:
            break
        _t.sleep(0.2)
    assert p["done"] and "result" in p, p
    assert p["result"]["answer"]
    assert client.get("/v1/collective/chat/result/nope", headers=H).status_code == 404


CF = {"cf-connecting-ip": "203.0.113.9", "cf-ray": "abc"}


def test_public_health_is_minimal_via_tunnel(api):
    client, _ = api
    d = client.get("/health", headers=CF).json()
    assert set(d) == {"status", "version"}
    full = client.get("/health").json()          # local scripts still get everything
    assert "checks" in full


def test_public_metrics_need_auth_via_tunnel(api):
    client, _ = api
    assert client.get("/metrics", headers=CF).status_code == 401
    assert client.get("/metrics", headers={**CF, "X-API-Key": "testkey"}).status_code == 200
    assert client.get("/metrics").status_code == 200


def test_logged_in_health_via_tunnel_is_full(api):
    client, _ = api
    assert login(client, headers={**H, **CF}).status_code == 200
    assert "checks" in client.get("/health", headers=CF).json()


def test_bad_job_status_filter_is_422(api):
    client, _ = api
    assert client.get("/v1/jobs?status_filter=nope", headers={"X-API-Key": "testkey"}).status_code == 422
