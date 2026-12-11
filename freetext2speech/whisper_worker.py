"""Runs faster-whisper in its own process.

A missing CUDA library can kill a process without a Python error. Running Whisper here means
the app survives and retries on CPU, and its GPU memory is released when the process ends.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path


def gpu_library_dirs() -> list[str]:
    """Folders where pip-installed CUDA libraries live (inside torch or the nvidia packages)."""
    dirs = []
    for package, patterns in (("torch", ["lib"]), ("nvidia", ["*/bin", "*/lib"])):
        spec = importlib.util.find_spec(package)
        for root in (spec.submodule_search_locations or []) if spec else []:
            for pattern in patterns:
                dirs += [str(p) for p in Path(root).glob(pattern) if p.is_dir()]
    return dirs


def child_env() -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join(filter(None, [env.get(key, ""), *gpu_library_dirs()]))
    return env


def main() -> int:
    audio, model_size, language, device, out = sys.argv[1:6]
    from faster_whisper import WhisperModel

    index = 0
    if device.startswith("cuda"):
        index = int(device.partition(":")[2] or 0)
        model = WhisperModel(model_size, device="cuda", device_index=index,
                             compute_type="int8_float16")
    else:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
    # Decode with our own ffmpeg and hand Whisper the samples. This avoids faster-whisper's
    # PyAV decoder, which fails on older PyAV versions ("unexpected keyword 'metadata_errors'").
    from freetext2speech.audio import load_audio
    samples = load_audio(audio, 16000)
    segments, _ = model.transcribe(samples, language=language or None, word_timestamps=True,
                                   condition_on_previous_text=False)
    words = [{"text": w.word.strip(), "start": float(w.start), "end": float(w.end)}
             for seg in segments for w in (seg.words or []) if w.word.strip()]
    Path(out).write_text(json.dumps(words), encoding="utf-8")
    sys.stdout.flush()
    os._exit(0)      # skip CUDA teardown, which can crash on some Windows setups


if __name__ == "__main__":
    raise SystemExit(main())
