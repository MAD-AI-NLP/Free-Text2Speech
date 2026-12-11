"""Voice-cloning engines. Heavy libraries are imported only when an engine is used.

An engine implements:
    load()                      download / load the model
    set_voice(wav, ref_text)    prepare the cloned voice from a clean WAV
    synthesize(text, style)     -> mono float32 numpy array at self.sample_rate
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from . import device as devices
from . import hub
from .tags import Style


class EngineError(RuntimeError):
    pass


def _to_numpy(wav) -> np.ndarray:
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().float().numpy()
    return np.asarray(wav, dtype=np.float32).squeeze()


class Engine:
    name = ""
    label = ""
    module = ""               # python module that must be installed
    install = ""
    needs_gpu = False
    wants_transcript = False  # True: clones better with the words spoken in the sample
    supports_emotion = False  # True: tags change how the model itself speaks
    languages: tuple[str, ...] = ("english",)
    max_chars = 300

    def __init__(self, language: str = "english", seed: int = 42, device: str = "auto"):
        language = language.strip().lower()
        if language not in self.languages:
            raise EngineError(f"{self.label} supports: {', '.join(self.languages)}")
        self.language, self.seed = language, seed
        self.sample_rate = 24000
        self.model = None
        if device not in devices.CHOICES:
            raise EngineError(f"Unknown device '{device}'.")
        self.requested_device = device
        self.device = "cpu"          # the device really used; set by load()
        self.gpu_name = ""
        self.notes: list[str] = []   # shown to the user as warnings
        self.progress = lambda fraction, message: None    # set by the pipeline

    def pick_device(self) -> str:
        info = devices.detect() if self.requested_device != "cpu" else devices.DeviceInfo()
        chosen = devices.resolve(self.requested_device, info)
        self.gpu_name = info.name if chosen.startswith("cuda") else ""
        if self.requested_device == "auto" and info.problem:
            self.notes.append(info.problem)
        return chosen

    @classmethod
    def installed(cls) -> bool:
        return importlib.util.find_spec(cls.module) is not None

    def _require(self):
        if not self.installed():
            raise EngineError(f"{self.label} is not installed. Run: {self.install}")

    def load(self) -> None:
        raise NotImplementedError

    def set_voice(self, wav: Path, ref_text: str = "") -> None:
        raise NotImplementedError

    def synthesize(self, text: str, style: Style) -> np.ndarray:
        raise NotImplementedError

    def reseed(self, offset: int = 0) -> None:
        import torch
        torch.manual_seed(self.seed + offset)


class PocketEngine(Engine):
    name, label, module = "pocket", "Pocket TTS", "pocket_tts"
    install = 'pip install -e ".[pocket]"'
    languages = ("english", "french", "german", "italian", "spanish", "portuguese", "dutch")
    max_chars = 400

    ACCESS_HELP = (
        "Voice cloning needs a one-time free setup: (1) accept the terms at "
        "https://huggingface.co/kyutai/pocket-tts  (2) run `hf auth login`  (3) try again."
    )

    def load(self):
        self._require()
        from pocket_tts import TTSModel
        target = self.pick_device()
        self.model = TTSModel.load_model(language=self.language)
        self.sample_rate = self.model.sample_rate
        if not getattr(self.model, "has_voice_cloning", True):
            self.model = None
            raise EngineError("The cloning weights could not be downloaded. " + self.ACCESS_HELP)
        self.device = "cpu"
        if target != "cpu":
            # Not an official Pocket TTS option, so "auto" falls back to the CPU if it fails.
            try:
                self.model.to(target)
                self.device = target
            except Exception as exc:
                if self.requested_device == "cuda":
                    raise
                self._to_cpu(exc)

    def _to_cpu(self, reason):
        self.model.to("cpu")
        self.device, self.gpu_name = "cpu", ""
        devices.free_memory()
        self.notes.append(f"Pocket TTS failed on the GPU, so it ran on CPU. ({reason})")

    def _gpu_safe(self, action):
        try:
            return action()
        except RuntimeError as exc:
            if self.device == "cpu" or self.requested_device == "cuda":
                raise
            self._to_cpu(exc)
            if self.voice_path is not None:
                self.state = self.model.get_state_for_audio_prompt(self.voice_path, truncate=True)
            return action()

    def set_voice(self, wav, ref_text=""):
        self.voice_path = None

        def clone():
            self.state = self.model.get_state_for_audio_prompt(Path(wav), truncate=True)

        self._gpu_safe(clone)
        self.voice_path = Path(wav)

    def synthesize(self, text, style):
        return _to_numpy(self._gpu_safe(lambda: self.model.generate_audio(self.state, text)))


class ChatterboxEngine(Engine):
    name, label, module = "chatterbox", "Chatterbox", "chatterbox"
    install = "pip install chatterbox-tts  (use a separate Python 3.11 environment)"
    supports_emotion = True

    def load(self):
        self._require()
        from chatterbox.tts import ChatterboxTTS
        self.device = self.pick_device()
        self.model = ChatterboxTTS.from_pretrained(device=self.device)
        self.sample_rate = self.model.sr

    def set_voice(self, wav, ref_text=""):
        self.model.prepare_conditionals(str(wav))

    def synthesize(self, text, style):
        return _to_numpy(self.model.generate(text, exaggeration=style.exaggeration,
                                             cfg_weight=style.cfg_weight))


def _is_out_of_memory(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


class QwenEngine(Engine):
    """Qwen3-TTS Base: the highest-quality engine here. Needs an NVIDIA GPU."""
    name, label, module = "qwen", "Qwen3-TTS", "qwen_tts"
    install = 'pip install -e ".[qwen]"'
    needs_gpu = True
    wants_transcript = True
    languages = ("english", "french", "german", "italian", "spanish", "portuguese",
                 "chinese", "japanese", "korean", "russian")
    max_chars = 350
    MODELS = {"1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"}
    MIN_GB_FOR_LARGE = 7.0     # total GPU memory needed before "auto" tries the 1.7B model
    size = "auto"              # auto | 1.7b | 0.6b

    def _load_model(self, size):
        import torch
        from qwen_tts import Qwen3TTSModel
        index = int(self.device.partition(":")[2] or 0)
        modern = torch.cuda.get_device_capability(index)[0] >= 8     # RTX 30 series and newer
        name = f"Qwen3-TTS {size.upper()}"
        try:
            source = hub.ensure(self.MODELS[size], self.progress, name)
        except ImportError:                  # huggingface_hub missing: let qwen_tts download it
            source = self.MODELS[size]
        self.progress(1.0, f"Loading {name} into GPU memory (usually 20-60 seconds) ...")
        self.model = Qwen3TTSModel.from_pretrained(
            source, device_map=self.device,
            dtype=torch.bfloat16 if modern else torch.float16, attn_implementation="sdpa")
        self.loaded_size = size
        self.label = f"Qwen3-TTS {size.upper()}"

    def load(self):
        self._require()
        if self.requested_device == "cpu":
            raise EngineError("Qwen3-TTS needs an NVIDIA GPU here. Use --engine pocket on CPU.")
        info = devices.detect()
        if not info.cuda:
            raise EngineError(info.problem or "No NVIDIA GPU found. Use --engine pocket on CPU.")
        self.device, self.gpu_name = f"cuda:{info.index}", info.name
        if self.size != "auto":
            size = self.size
        else:
            size = "1.7b" if info.total_gb >= self.MIN_GB_FOR_LARGE else "0.6b"
        try:
            self._load_model(size)
            return
        except Exception as exc:
            if not _is_out_of_memory(exc):
                raise
            if size != "1.7b" or self.size != "auto":
                raise EngineError("The GPU ran out of memory. Close other programs that use "
                                  "it, or choose --qwen-model 0.6b.") from exc
        self.model = None                  # retry outside "except" so the memory is released
        devices.free_memory()
        self.notes.append("Qwen 1.7B did not fit in GPU memory, so the 0.6B model was used.")
        self._load_model("0.6b")

    def set_voice(self, wav, ref_text=""):
        # Without a transcript, fall back to the speaker embedding (lower similarity).
        self.prompt = self.model.create_voice_clone_prompt(
            ref_audio=str(wav), ref_text=ref_text or None, x_vector_only_mode=not ref_text)

    def synthesize(self, text, style):
        try:
            wavs, self.sample_rate = self.model.generate_voice_clone(
                text=[text], language=[self.language.title()], voice_clone_prompt=self.prompt,
                max_new_tokens=2048)
        except RuntimeError as exc:
            if _is_out_of_memory(exc):
                raise EngineError("The GPU ran out of memory. Close other programs that use "
                                  "it, or use the 0.6B model (--qwen-model 0.6b).") from exc
            raise
        return _to_numpy(wavs[0])


class DemoEngine(Engine):
    """NOT speech: beeps with realistic lengths, to test the app without any model."""
    name, label, module = "demo", "Demo (beeps, no speech)", "numpy"
    languages = PocketEngine.languages

    def load(self):
        self.model = True

    def set_voice(self, wav, ref_text=""):
        pass

    def reseed(self, offset=0):
        pass

    def synthesize(self, text, style):
        sr, parts = self.sample_rate, []
        for word in text.split():
            n = int(sr * min(0.6, 0.07 + 0.045 * len(word)))
            t = np.arange(n) / sr
            fade = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.015 * sr))
            parts += [0.25 * np.sin(2 * math.pi * 220 * t) * fade, np.zeros(int(0.06 * sr))]
        return np.concatenate(parts).astype(np.float32)


ENGINES: dict[str, type[Engine]] = {
    e.name: e for e in (PocketEngine, ChatterboxEngine, QwenEngine, DemoEngine)}


def choose_engine(language: str = "english", device: str = "auto",
                  info: devices.DeviceInfo | None = None) -> str:
    """Pick the engine for this machine: Qwen on a suitable GPU, otherwise Pocket TTS."""
    language = language.lower()
    if device != "cpu":
        info = info or devices.detect()
        if (info.cuda and info.total_gb >= 3.5 and QwenEngine.installed()
                and language in QwenEngine.languages):
            return "qwen"
    for engine in (PocketEngine, ChatterboxEngine):
        if engine.installed() and language in engine.languages:
            return engine.name
    if QwenEngine.installed() and language in QwenEngine.languages:
        return "qwen"        # only Qwen is installed: loading it explains what is wrong with the GPU
    return "pocket"          # not installed: loading it explains how to install it


def create_engine(name: str, language: str = "english", seed: int = 42, device: str = "auto",
                  qwen_model: str = "auto") -> Engine:
    if name == "auto":
        name = choose_engine(language, device)
    if name not in ENGINES:
        raise EngineError(f"Unknown engine '{name}'. Choose from: {', '.join(ENGINES)}")
    engine = ENGINES[name](language=language, seed=seed, device=device)
    if name == "qwen":
        engine.size = qwen_model
    return engine
