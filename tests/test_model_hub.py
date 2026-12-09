from pathlib import Path
from app.model_hub import ModelHub


def test_model_hub_detects_gguf_and_wan_folder(tmp_path):
    hub = ModelHub(tmp_path)
    repo = hub.store / 'owner--small-model'
    repo.mkdir(parents=True)
    (repo / 'model.gguf').write_bytes(b'gguf')
    wan = tmp_path / 'Wan2.2-TI2V-5B'
    wan.mkdir()
    (wan / 'config.json').write_text('{}')
    found = hub.local()
    assert {m['id'] for m in found} == {'owner--small-model', 'Wan2.2-TI2V-5B'}
    gguf = next(m for m in found if m['id'] == 'owner--small-model')
    assert gguf['format'] == 'GGUF'
    assert gguf['size_bytes'] == 4
    wan_item = next(m for m in found if m['id'] == 'Wan2.2-TI2V-5B')
    assert wan_item['runnable'] is False


def test_install_rejects_invalid_repo_id(tmp_path):
    import asyncio
    hub = ModelHub(tmp_path)
    try:
        asyncio.run(hub.install('../unsafe'))
    except ValueError as exc:
        assert 'Hugging Face repo ID' in str(exc)
    else:
        raise AssertionError('unsafe repo ID was accepted')


def test_install_is_queued_and_finishes_with_verified_marker(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    class FinishedProcess:
        returncode = 0

    async def run():
        hub = ModelHub(tmp_path)
        async def fake_create(*args, **kwargs):
            dest = Path(kwargs['env']['BOSS_HF_DEST'])
            dest.mkdir(parents=True, exist_ok=True)
            (dest / 'config.json').write_text('{}')
            return FinishedProcess()
        monkeypatch.setattr(asyncio, 'create_subprocess_exec', fake_create)
        queued = await hub.install('owner/model')
        assert queued['status'] == 'queued'
        await asyncio.sleep(0.05)
        finished = next(j for j in hub.job_list() if j['job_id'] == queued['job_id'])
        assert finished['status'] == 'completed'
        assert finished['progress'] == 100
        assert (Path(finished['path']) / '.boss-model-complete.json').is_file()
        assert hub.local()[0]['status'] == 'downloaded and verified'

    asyncio.run(run())


def test_curated_catalog_contains_download_methods_and_categories(tmp_path):
    hub = ModelHub(tmp_path)
    catalog = hub.catalog()
    assert catalog
    assert {x['category'] for x in catalog} >= {'chat', 'vision', 'image', 'video', 'audio', 'embedding'}
    assert {x['method'] for x in catalog} == {'ollama', 'huggingface', 'video_setup'}
    assert all(('/' in x['model_id']) if x['method']=='huggingface' else bool(x['model_id']) for x in catalog)
    assert all(x['runtime_status'] in {'ready', 'runtime_available', 'runtime_not_installed'} for x in catalog)


def test_video_addons_show_in_the_catalog_with_their_own_install_marker(tmp_path, monkeypatch):
    """LTX-2.5, S2V and Animate are listed on the Models page. Each is installed by
    its own data/<addon>.ready, and can only be installed once the video engine is."""
    data = tmp_path / 'data'
    data.mkdir()
    # patch the globals of the module ModelHub really lives in: other test files drop
    # and re-import app.*, so a fresh `import app.model_hub` can be a different module
    monkeypatch.setitem(ModelHub.catalog.__globals__, 'BASE_DIR', tmp_path)

    def addons():
        return {x['addon']: x for x in ModelHub(tmp_path).catalog() if x.get('addon')}

    found = addons()
    assert set(found) == {'ltx', 's2v', 'animate'}
    ltx = found['ltx']
    assert (ltx['id'], ltx['method'], ltx['category']) == ('ltx25-video', 'video_setup', 'video')
    assert 'LTX-2.5' in ltx['name'] and 'Hugging Face token' in ltx['description']
    assert all(x['download_status'] == 'not_downloaded' and x['engine_ready'] is False
               for x in found.values())

    (data / 'video.ready').touch()                    # the engine alone installs no add-on
    assert all(x['download_status'] == 'not_downloaded' and x['engine_ready'] is True
               for x in addons().values())

    (data / 'ltx.ready').touch()
    found = addons()
    assert found['ltx']['download_status'] == 'downloaded'
    assert found['s2v']['download_status'] == found['animate']['download_status'] == 'not_downloaded'


def test_download_job_history_survives_modelhub_restart(tmp_path):
    import json, time
    hub = ModelHub(tmp_path)
    job = {'job_id':'persist123','repo_id':'owner/model','status':'failed','progress':None,
           'downloaded_bytes':0,'files':0,'path':str(hub.store/'owner--model'), 'error':'test',
           'created_at':time.time(),'updated_at':time.time()}
    hub.jobs[job['job_id']] = job
    hub._persist(job)
    again = ModelHub(tmp_path)
    assert any(x['job_id']=='persist123' and x['status']=='failed' for x in again.job_list())


def test_active_jobs_mark_interrupted_after_restart(tmp_path):
    import time
    hub = ModelHub(tmp_path)
    job = {'job_id':'active123','repo_id':'owner/model','status':'downloading','progress':None,
           'downloaded_bytes':0,'files':0,'path':str(hub.store/'owner--model'), 'error':None,
           'created_at':time.time(),'updated_at':time.time()}
    hub._persist(job)
    again = ModelHub(tmp_path)
    recovered = next(x for x in again.job_list() if x['job_id']=='active123')
    assert recovered['status']=='interrupted'


def test_download_cancel_and_byte_progress_are_persisted(tmp_path, monkeypatch):
    import asyncio
    from pathlib import Path

    class WaitingProcess:
        returncode = None
        async def wait(self):
            self.returncode = -15
            return self.returncode
        def terminate(self):
            self.returncode = -15
        def kill(self):
            self.returncode = -9

    async def scenario():
        hub = ModelHub(tmp_path)
        async def fake_create(*args, **kwargs):
            dest = Path(kwargs['env']['BOSS_HF_DEST'])
            dest.mkdir(parents=True, exist_ok=True)
            (dest / 'weights.bin').write_bytes(b'x' * 128)
            return WaitingProcess()
        monkeypatch.setattr(asyncio, 'create_subprocess_exec', fake_create)
        queued = await hub.install('owner/progress-model')
        await asyncio.sleep(1.1)
        current = next(x for x in hub.job_list() if x['job_id'] == queued['job_id'])
        assert current['downloaded_bytes'] >= 128
        await hub.cancel(queued['job_id'])
        await asyncio.sleep(1.1)
        final = next(x for x in hub.job_list() if x['job_id'] == queued['job_id'])
        assert final['status'] == 'cancelled'
        persisted = ModelHub(tmp_path)
        assert next(x for x in persisted.job_list() if x['job_id'] == queued['job_id'])['status'] == 'cancelled'

    asyncio.run(scenario())


def test_ollama_names_allow_community_models():
    from app.model_hub import OLLAMA_RE
    for ok in ("dolphin3", "qwen3:14b", "huihui_ai/Qwen3.8-abliterated:27b", "huihui_ai/qwen3.5-abliterated:4B"):
        assert OLLAMA_RE.fullmatch(ok), ok
    for bad in ("../x", "a/b/c", "x; rm -rf /", "/abs", "a:b:c", ""):
        assert not OLLAMA_RE.fullmatch(bad), bad
