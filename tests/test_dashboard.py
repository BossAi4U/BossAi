"""
Dashboard and its supporting endpoints.

The dashboard's whole value is that its numbers are real. These tests check the
ways it could quietly lie or leak:

  * a metric that cannot be read shown as 0 instead of unavailable
  * model output rendered as HTML, so a model's <script> executes
  * the config editor writing a file that does not load
  * a media path escaping the media directory
  * the API key appearing in a response or a log
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.mock_ollama import mock_ollama  # noqa: E402

KEY = {"X-API-Key": "testkey"}


@pytest.fixture
def api(tmp_path):
    with mock_ollama() as (url, state):
        env = {
            "BOSS_HOME": str(tmp_path),
            "BOSS_CONFIG_DIR": str(tmp_path / "config"),
            "BOSS_OLLAMA_BASE_URL": url,
            "BOSS_API_KEYS": "testkey",
            "BOSS_GPU_ENABLED": "false",
            "BOSS_LOGGING_LEVEL": "WARNING",
            "BOSS_MONITORING_METRICS_ENABLED": "false",
            "BOSS_ROUTER_STAGE2_ENABLED": "false",
            "BOSS_AGENT_ENABLED": "true",
        }
        # a writable copy of the config, so the editor tests cannot touch the repo
        import shutil
        shutil.copytree(ROOT / "config", tmp_path / "config")
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        for mod in [m for m in sys.modules if m.startswith("app")]:
            del sys.modules[mod]
        try:
            import app.main as main
            with TestClient(main.app) as client:
                yield client, state, main, tmp_path
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for mod in [m for m in sys.modules if m.startswith("app")]:
                del sys.modules[mod]


# ---------------------------------------------------------------------------
# the page itself
# ---------------------------------------------------------------------------


def test_dashboard_page_is_served_and_self_contained(api):
    """
    No CDN. A GPU server often has restricted outbound network, and a dashboard
    that needs three CDNs is blank exactly when you need it.
    """
    client, _, _, _ = api
    r = client.get("/dashboard")
    assert r.status_code == 200
    html = r.text
    assert "BOSS AI MODEL V8" in html
    assert "Build By Ali Raja" in html

    external = re.findall(r'(?:src|href)\s*=\s*["\'](https?://[^"\']+)', html)
    assert not external, f"the dashboard pulls external resources: {external}"
    assert "/static/dashboard.js" in html


def test_dashboard_js_is_served(api):
    client, _, _, _ = api
    r = client.get("/static/dashboard.js")
    assert r.status_code == 200
    assert "Build By Ali Raja" in r.text


def test_dashboard_page_contains_no_data_and_needs_no_auth(api):
    """
    The page is unauthenticated because it holds nothing. Every data call it
    makes is authenticated like any other client.
    """
    client, _, _, _ = api
    html = client.get("/dashboard").text
    assert "testkey" not in html
    assert "BOSS_API_KEYS" in html  # it tells you where to find your key
    # and it does not ship any model names or metrics baked in
    assert "qwen3" not in html.lower()


def test_dashboard_js_never_renders_model_output_as_html(api):
    """
    A model that emits <script> must not execute it. Model and user text goes
    through textContent; innerHTML is only used for our own markup.
    """
    client, _, _, _ = api
    js = client.get("/static/dashboard.js").text
    # the chat body and log messages are the untrusted paths
    assert "class: 'body', text: m.body" in js
    assert "text: l.msg || l.raw" in js
    assert "escapeHtml" in js, "no HTML escaping helper is present"


# ---------------------------------------------------------------------------
# honesty of the numbers
# ---------------------------------------------------------------------------


def test_metrics_reports_unreadable_gpu_as_unavailable_not_zero(api):
    client, _, _, _ = api
    d = client.get("/v1/metrics", headers=KEY).json()
    gpu = d["gpu"]
    assert gpu["available"] is False
    assert "error" in gpu
    # it must NOT claim a total or a usage figure it cannot read
    assert gpu.get("vram_total_mb") in (None, 0)
    assert "vram_used_mb" not in gpu or gpu["vram_used_mb"] in (None, 0)
    assert d["build_by"] == "Ali Raja"


def test_metrics_includes_real_host_numbers(api):
    client, _, _, _ = api
    d = client.get("/v1/metrics", headers=KEY).json()
    host = d["host"]
    if "error" not in host:
        assert host["ram_total_mb"] > 0
        assert isinstance(host["cpu_pct"], (int, float))


def test_every_dashboard_endpoint_requires_auth(api):
    client, _, _, _ = api
    for path in ("/v1/metrics", "/v1/logs", "/v1/config", "/v1/media",
                 "/v1/eval/report", "/v1/training/stats", "/v1/agent/status",
                 "/v1/multimodal/status", "/v1/gpu/leases"):
        r = client.get(path)
        assert r.status_code == 401, f"{path} is readable without a key"


# ---------------------------------------------------------------------------
# config editor
# ---------------------------------------------------------------------------


def test_config_endpoint_serves_the_three_files_without_secrets(api):
    client, _, _, _ = api
    d = client.get("/v1/config", headers=KEY).json()
    assert set(d["files"]) == {"settings.yaml", "routing.yaml", "models.yaml"}
    blob = json.dumps(d)
    assert "testkey" not in blob
    assert "BOSS_API_KEYS=" not in blob
    assert "never served here" in d["note"]


def test_config_editor_refuses_an_invalid_file_and_writes_nothing(api):
    """An engine running on a config it half understood is the failure to avoid."""
    client, _, _, tmp = api
    before = (tmp / "config" / "settings.yaml").read_text("utf-8")

    r = client.post("/v1/config", headers=KEY, json={
        "file": "settings.yaml", "content": "gpu:\n  reserve_mb: -500\n"})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["valid"] is False
    assert "Nothing was written" in detail["note"]
    assert (tmp / "config" / "settings.yaml").read_text("utf-8") == before, "the file was written anyway"


def test_config_editor_rejects_unparseable_yaml(api):
    client, _, _, tmp = api
    before = (tmp / "config" / "routing.yaml").read_text("utf-8")
    r = client.post("/v1/config", headers=KEY, json={
        "file": "routing.yaml", "content": "classes: [unclosed\n"})
    assert r.status_code == 422
    assert (tmp / "config" / "routing.yaml").read_text("utf-8") == before


def test_config_editor_saves_valid_yaml_with_a_backup_and_diff(api):
    client, _, _, tmp = api
    original = (tmp / "config" / "settings.yaml").read_text("utf-8")
    changed = original.replace("max_concurrent_inference: 2",
                               "max_concurrent_inference: 3")
    assert changed != original

    r = client.post("/v1/config", headers=KEY,
                    json={"file": "settings.yaml", "content": changed})
    assert r.status_code == 200
    d = r.json()
    assert d["valid"] is True
    assert d["restart_required"] is True
    assert d["diff"], "no diff was returned"
    assert (tmp / "config" / "settings.yaml").read_text("utf-8") == changed
    backups = list((tmp / "backups").glob("settings.yaml.*.bak"))
    assert backups, "no backup was taken before overwriting"
    assert backups[0].read_text("utf-8") == original


def test_config_editor_rejects_an_unknown_file(api):
    client, _, _, _ = api
    r = client.post("/v1/config", headers=KEY,
                    json={"file": "../../.env", "content": "x: 1"})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# media
# ---------------------------------------------------------------------------


def test_media_listing_is_empty_and_says_where(api):
    client, _, _, _ = api
    d = client.get("/v1/media", headers=KEY).json()
    assert d["items"] == []
    assert "media" in d["dir"]


def test_media_file_path_cannot_escape_the_media_directory(api):
    client, _, _, tmp = api
    secret = tmp / "secret.txt"
    secret.write_text("TOP SECRET")

    for bad in ("../secret.txt", "../../secret.txt", "/etc/passwd",
                "..%2F..%2Fsecret.txt"):
        r = client.get("/v1/media/file", headers=KEY, params={"path": bad})
        assert r.status_code in (400, 404), f"{bad} returned {r.status_code}"
        assert "TOP SECRET" not in r.text


def test_media_file_serves_a_real_file(api):
    client, _, _, tmp = api
    media = tmp / "data" / "media"
    media.mkdir(parents=True, exist_ok=True)
    (media / "out.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    listing = client.get("/v1/media", headers=KEY).json()
    assert any(i["name"] == "out.png" for i in listing["items"])
    r = client.get("/v1/media/file", headers=KEY, params={"path": "out.png"})
    assert r.status_code == 200
    assert r.content.startswith(b"\x89PNG")


# ---------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------


def test_logs_endpoint_handles_a_missing_file(api):
    client, _, _, _ = api
    d = client.get("/v1/logs", headers=KEY).json()
    assert "lines" in d


def test_logs_never_contain_the_api_key(api):
    """The redacting filter is attached to every handler, not just one."""
    client, _, _, tmp = api
    client.get("/v1/models", headers=KEY)
    client.post("/v1/collective/chat", headers=KEY, json={
        "messages": [{"role": "user", "content": "hello"}], "stream": False})

    d = client.get("/v1/logs", headers=KEY, params={"n": 500}).json()
    blob = json.dumps(d)
    assert "testkey" not in blob

    log_file = tmp / "logs" / "boss-ai.log"
    if log_file.is_file():
        assert "testkey" not in log_file.read_text("utf-8")


def test_logs_filter_by_level(api):
    client, _, _, _ = api
    r = client.get("/v1/logs", headers=KEY, params={"level": "ERROR", "n": 20})
    assert r.status_code == 200
    for line in r.json()["lines"]:
        assert line.get("level") in ("ERROR", "RAW")


# ---------------------------------------------------------------------------
# eval report
# ---------------------------------------------------------------------------


def test_eval_report_says_when_none_has_been_run(api):
    client, _, _, _ = api
    d = client.get("/v1/eval/report", headers=KEY).json()
    assert d["exists"] is False
    assert "bash eval.sh" in d["note"]


def test_eval_report_flags_an_example_as_not_a_result(api):
    """A mock-derived report must never be mistaken for evidence."""
    client, _, _, tmp = api
    ev = tmp / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "report.EXAMPLE.md").write_text("# Example\nall modes tie\n")

    d = client.get("/v1/eval/report", headers=KEY).json()
    assert d["exists"] is True
    assert d["is_example"] is True
    assert d["file"].endswith("EXAMPLE.md")


def test_real_report_outranks_the_example(api):
    client, _, _, tmp = api
    ev = tmp / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "report.EXAMPLE.md").write_text("# Example\n")
    (ev / "report.md").write_text("# Real report\nverdict: collective wins\n")

    d = client.get("/v1/eval/report", headers=KEY).json()
    assert d["is_example"] is False
    assert "Real report" in d["markdown"]


# ---------------------------------------------------------------------------
# feedback -> training loop
# ---------------------------------------------------------------------------


def test_feedback_validates_and_records(api):
    client, state, _, tmp = api
    state.default_answer = " ".join(["substantive"] * 40)
    chat = client.post("/v1/collective/chat", headers=KEY, json={
        "messages": [{"role": "user", "content": "compare postgres and mysql for our workload"}],
        "stream": False, "use_cache": False})
    job_id = chat.json()["job_id"]

    assert client.post("/v1/feedback", headers=KEY, json={"vote": 1}).status_code == 422
    assert client.post("/v1/feedback", headers=KEY,
                       json={"job_id": job_id, "vote": 5}).status_code == 422

    r = client.post("/v1/feedback", headers=KEY, json={"job_id": job_id, "vote": 1})
    assert r.status_code == 200
    assert r.json()["recorded"] is True
    assert "Nothing is trained automatically" in r.json()["note"]


def test_interaction_is_logged_and_becomes_a_dataset_sample(api):
    """The full Track B loop: answer -> log -> feedback -> promoted."""
    client, state, _, tmp = api
    state.default_answer = " ".join(["substantive detail"] * 25)
    chat = client.post("/v1/collective/chat", headers=KEY, json={
        "messages": [{"role": "user", "content": "compare postgres and mysql for our workload"}],
        "stream": False, "use_cache": False})
    job_id = chat.json()["job_id"]

    logs = list((tmp / "data" / "training").glob("interactions-*.jsonl"))
    assert logs, "nothing was logged for training"
    recs = [json.loads(l) for l in logs[0].read_text("utf-8").splitlines() if l.strip()]
    assert any(r["job_id"] == job_id for r in recs)

    before = client.post("/v1/training/dataset", headers=KEY).json()
    assert before["promoted"] == 0        # no signal yet

    client.post("/v1/feedback", headers=KEY, json={"job_id": job_id, "vote": 1})
    after = client.post("/v1/training/dataset", headers=KEY).json()
    assert after["promoted"] == 1
    assert after["by_source"] == {"thumbs_up": 1}
    assert after["ready"] is False        # one sample is not a dataset
    assert "too few" in after["verdict"]


def test_training_stats_says_nothing_is_trained(api):
    client, _, _, _ = api
    d = client.get("/v1/training/stats", headers=KEY).json()
    assert d["enabled"] is True
    assert "Nothing is trained" in d["note"]
