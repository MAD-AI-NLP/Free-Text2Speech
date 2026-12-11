"""Any audio file (MP3, WAV, ...) -> subtitles (SRT) and word timestamps, with Whisper.

No voice cloning here: this only listens to the audio and writes down what is said.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import audio, hub, timestamps
from . import device as devices
from .timestamps import DEFAULT_MAX_WORDS

Progress = Callable[[float, str], None]


@dataclass
class SubtitleResult:
    srt: Path
    csv: Path
    json: Path
    duration: float
    device: str = "cpu"
    seconds: float = 0.0
    sentences: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def subtitles_from_audio(path: str | Path, out_dir: str | Path, name: str | None = None,
                         language: str = "auto", whisper_model: str = "small",
                         device: str = "auto", max_words: int = DEFAULT_MAX_WORDS,
                         progress: Progress | None = None) -> SubtitleResult:
    """Transcribe `path` and write <name>.srt, <name>_sentences.csv, <name>_timestamps.json."""
    say = progress or (lambda fraction, message: None)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or path.stem
    started = time.perf_counter()

    say(0.02, "Reading the audio")
    duration = len(audio.load_audio(path, 16000)) / 16000
    if duration < 0.3:
        raise ValueError("The audio file is empty or too short.")

    hub.ensure_whisper(whisper_model, lambda f, m: say(0.05 + 0.25 * f, m))
    target = devices.resolve(device)
    where = "the GPU" if target.startswith("cuda") else "the CPU"
    say(0.30, f"Listening to the audio with Whisper on {where} "
              f"({duration / 60:.1f} min of audio, this can take a while)")
    words, used, note = timestamps.transcribe(path, whisper_model, language, target)
    warnings = [note] if note else []
    if not words:
        raise ValueError("No speech was found in this audio file.")

    say(0.95, "Writing the subtitles")
    timed = [{"text": w["text"], "start": w["start"], "end": min(w["end"], duration),
              "unit": 0, "tag": ""} for w in words]
    seconds = time.perf_counter() - started
    outputs = timestamps.write_outputs(out_dir / name, timed, duration, {
        "source": "audio", "word_timing": "whisper", "whisper_model": whisper_model,
        "whisper_device": used, "language": language, "processing_seconds": round(seconds, 1)},
        max_words)
    say(1.0, "Done")
    return SubtitleResult(duration=duration, device=used, seconds=seconds, warnings=warnings,
                          sentences=timestamps.build_sentences(timed), **outputs)
