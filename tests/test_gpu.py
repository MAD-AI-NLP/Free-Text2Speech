"""GPU selection logic, tested with simulated hardware (no GPU needed)."""
import sys
import types

import pytest

from freetext2speech import device, engines, timestamps
from freetext2speech.tags import style_for

RTX = device.DeviceInfo(cuda=True, name="NVIDIA GeForce RTX 3070 Ti", total_gb=8.0, free_gb=7.0,
                        torch_version="2.11.0+cu128", torch_cuda="12.8",
                        driver_gpu="NVIDIA GeForce RTX 3070 Ti")
CPU_BUILD = device.DeviceInfo(torch_version="2.11.0+cpu", driver_gpu="NVIDIA GeForce RTX 3070 Ti")


def test_resolve():
    assert device.resolve("auto", RTX) == "cuda:0"
    assert device.resolve("cpu", RTX) == "cpu"
    assert device.resolve("auto", device.DeviceInfo()) == "cpu"
    with pytest.raises(device.DeviceError, match="CPU-only build"):
        device.resolve("cuda", CPU_BUILD)
    assert "cu128" in CPU_BUILD.problem and not RTX.problem


def test_engine_choice(monkeypatch):
    for cls in (engines.PocketEngine, engines.QwenEngine):
        monkeypatch.setattr(cls, "installed", classmethod(lambda c: True))
    assert engines.choose_engine("english", "auto", RTX) == "qwen"
    assert engines.choose_engine("english", "cpu", RTX) == "pocket"
    assert engines.choose_engine("dutch", "auto", RTX) == "pocket"
    assert engines.choose_engine("english", "auto", CPU_BUILD) == "pocket"


def test_qwen_only_install_reports_the_gpu_problem(monkeypatch):
    monkeypatch.setattr(engines.QwenEngine, "installed", classmethod(lambda c: True))
    for cls in (engines.PocketEngine, engines.ChatterboxEngine):
        monkeypatch.setattr(cls, "installed", classmethod(lambda c: False))
    monkeypatch.setattr(device, "detect", lambda: CPU_BUILD)
    with pytest.raises(engines.EngineError, match="CPU-only build"):
        engines.create_engine("auto").load()


def fake_qwen(monkeypatch, fits):
    """Replace torch and qwen_tts; loading succeeds only for model ids containing `fits`."""
    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            calls.append((model_id, kw))
            if fits not in model_id:
                raise RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")
            return cls()

    torch = types.SimpleNamespace(bfloat16="bf16", float16="f16", cuda=types.SimpleNamespace(
        get_device_capability=lambda i: (8, 7), is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(Qwen3TTSModel=Model))
    monkeypatch.setattr(engines.QwenEngine, "installed", classmethod(lambda c: True))
    monkeypatch.setattr(device, "detect", lambda: RTX)
    monkeypatch.setattr(engines.hub, "ensure", lambda repo, say, label, patterns=None: repo)
    return calls


def test_qwen_runs_large_model_on_8gb_gpu(monkeypatch):
    calls = fake_qwen(monkeypatch, fits="1.7B")
    engine = engines.create_engine("qwen")
    engine.load()
    assert engine.device == "cuda:0" and engine.gpu_name == RTX.name
    assert calls[0][1] == {"device_map": "cuda:0", "dtype": "bf16", "attn_implementation": "sdpa"}
    assert not engine.notes


def test_qwen_falls_back_to_small_model(monkeypatch):
    calls = fake_qwen(monkeypatch, fits="0.6B")
    engine = engines.create_engine("qwen")
    engine.load()
    assert [c[0].split("-")[-2] for c in calls] == ["1.7B", "0.6B"]
    assert "0.6B" in engine.notes[0]


def test_qwen_respects_explicit_model(monkeypatch):
    fake_qwen(monkeypatch, fits="0.6B")
    with pytest.raises(engines.EngineError, match="out of memory"):
        engines.create_engine("qwen", qwen_model="1.7b").load()


@pytest.mark.parametrize("requested", ["auto", "cuda"])
def test_pocket_gpu_failure(monkeypatch, requested):
    class Model:
        sample_rate, has_voice_cloning, where = 24000, True, "cpu"

        def to(self, where):
            self.where = where

        def get_state_for_audio_prompt(self, path, truncate):
            return "state"

        def generate_audio(self, state, text):
            if self.where != "cpu":
                raise RuntimeError("device mismatch")
            return [0.1, 0.2]

    tts = types.SimpleNamespace(TTSModel=types.SimpleNamespace(load_model=lambda language: Model()))
    monkeypatch.setitem(sys.modules, "pocket_tts", tts)
    monkeypatch.setattr(engines.PocketEngine, "installed", classmethod(lambda c: True))
    monkeypatch.setattr(device, "detect", lambda: RTX)
    monkeypatch.setattr(device, "free_memory", lambda: None)
    engine = engines.create_engine("pocket", device=requested)
    engine.load()
    assert engine.device == "cuda:0"
    engine.set_voice("voice.wav")
    if requested == "cuda":                    # the GPU was required: do not hide the failure
        with pytest.raises(RuntimeError):
            engine.synthesize("hello", style_for("neutral"))
    else:
        assert len(engine.synthesize("hello", style_for("neutral"))) == 2
        assert engine.device == "cpu" and engine.notes


def test_whisper_retries_on_cpu(monkeypatch):
    def worker(path, size, language, where):
        if where.startswith("cuda"):
            raise RuntimeError("Could not load cublas64_12.dll")
        return [{"text": "hi", "start": 0.0, "end": 0.2}]

    monkeypatch.setattr(timestamps, "_run_worker", worker)
    words, used, note = timestamps.transcribe("a.mp3", device="cuda:0")
    assert words and used == "cpu" and "cublas" in note


def test_whisper_worker_crash_is_reported(tmp_path):
    """The real subprocess: a failure comes back as an error, not a crash of the app."""
    with pytest.raises(RuntimeError):
        timestamps._run_worker(tmp_path / "missing.wav", "no-such-model", "english", "cpu")


def test_whisper_gets_samples_not_a_file_path(tmp_path, monkeypatch):
    """Regression: old PyAV breaks faster-whisper's own decoder ('metadata_errors').
    The worker must decode the audio itself and pass an array."""
    import numpy as np

    from freetext2speech import audio

    stub = tmp_path / "stub" / "faster_whisper"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text('''
from types import SimpleNamespace as N
class WhisperModel:
    def __init__(self, *a, **k): pass
    def transcribe(self, audio, **k):
        if isinstance(audio, str):
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
        w = [N(word=" hello", start=0.0, end=0.3)]
        return [N(words=w)], None
''')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "stub"))
    wav = audio.write_wav(tmp_path / "a.wav", 0.3 * np.sin(np.arange(16000) / 5).astype("float32"), 16000)
    words = timestamps._run_worker(wav, "small", "english", "cpu")
    assert words == [{"text": "hello", "start": 0.0, "end": 0.3}]


def test_broken_torch_is_reported_not_crashed(monkeypatch):
    class Broken:                      # importing "torch" raises what Windows raised for the user
        def find_spec(self, name, path=None, target=None):
            return None
    monkeypatch.setitem(sys.modules, "torch", None)   # None makes `import torch` raise ImportError
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "torch":
            raise OSError("[WinError 127] Error loading c10_cuda.dll")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.setattr(device, "nvidia_smi_gpu", lambda: "NVIDIA GeForce RTX 3070 Ti")
    info = device.detect()
    assert not info.cuda and "c10_cuda.dll" in info.problem and "3.12" in info.problem
    assert "c10_cuda.dll" in device.report(info)
    with pytest.raises(device.DeviceError, match="cannot be loaded"):
        device.resolve("cuda", info)
    assert device.resolve("auto", info) == "cpu"
