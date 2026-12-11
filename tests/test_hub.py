import time
import types

import pytest

from freetext2speech import hub


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A fake Hugging Face: a 10 MB model that 'downloads' in steps into the cache folder."""
    import huggingface_hub
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    blobs = tmp_path / "models--org--model" / "blobs"
    state = {"offline": False, "calls": 0}

    class Api:
        def model_info(self, repo, files_metadata=False):
            return types.SimpleNamespace(siblings=[
                types.SimpleNamespace(rfilename="model.safetensors", size=10 * 1024**2),
                types.SimpleNamespace(rfilename="README.md", size=5 * 1024**2)])

    def download(repo, allow_patterns=None, local_files_only=False):
        state["calls"] += 1
        if state["offline"] and not local_files_only:
            raise ConnectionError("offline")
        blobs.mkdir(parents=True, exist_ok=True)
        part = blobs / "abc.incomplete"
        if not local_files_only:
            for _ in range(5):                       # 2 MB per step
                with open(part, "ab") as f:
                    f.write(b"x" * 2 * 1024**2)
                time.sleep(0.4)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return state, blobs


def test_download_reports_percent_speed_and_never_goes_backwards(fake_hub):
    seen = []
    path = hub.ensure("org/model", lambda f, m: seen.append((f, m)), "Test model",
                      patterns=["*.safetensors"])           # README is not counted
    assert path.endswith("snapshot")
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and 0 <= min(fractions) and max(fractions) <= 1
    texts = [m for _, m in seen]
    assert "10 MB" in texts[0] and any("%" in t and "MB/s" in t for t in texts)
    assert any("of 10 MB" in t for t in texts)


def test_cached_model_is_not_shown_as_a_download(fake_hub):
    state, blobs = fake_hub
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 10 * 1024**2)
    seen = []
    hub.ensure("org/model", lambda f, m: seen.append(m), "Test model", patterns=["*.safetensors"])
    assert seen == ["Loading Test model from your disk"]


def test_offline_uses_the_files_on_disk(fake_hub):
    state, _ = fake_hub
    state["offline"] = True
    assert hub.ensure("org/model", lambda f, m: None, "Test model").endswith("snapshot")
    assert state["calls"] == 2


def test_whisper_download_failures_are_ignored(monkeypatch):
    monkeypatch.setattr(hub, "ensure", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    hub.ensure_whisper("small", lambda f, m: None)
    assert hub.whisper_repo("small") == "Systran/faster-whisper-small"
    assert hub.whisper_repo("me/custom") == "me/custom"
