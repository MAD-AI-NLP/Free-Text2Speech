"""Model downloads with visible progress (percent, speed, time left).

Hugging Face downloads are silent when a library loads a model by itself, so the app downloads
the files first and reports progress by watching the cache folder grow. The progress display is
only informational: if anything about it fails, the download still happens.
"""
from __future__ import annotations

import fnmatch
import threading
import time
from collections.abc import Callable
from pathlib import Path

Progress = Callable[[float, str], None]


def _cache_dir(repo_id: str) -> Path:
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))


def _bytes_on_disk(repo_id: str) -> int:
    """Bytes downloaded so far, including partial files (symlinks are not counted twice)."""
    total = 0
    for part in ("blobs", "snapshots"):
        for p in (_cache_dir(repo_id) / part).rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def remote_size(repo_id: str, patterns: list[str] | None = None) -> int:
    """Total size in bytes of the files to download (0 if it cannot be found out)."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo_id, files_metadata=True)
        return sum(s.size or 0 for s in info.siblings
                   if not patterns or any(fnmatch.fnmatch(s.rfilename, pat) for pat in patterns))
    except Exception:
        return 0


def _size(n: float) -> str:
    return f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / 1024**2:.0f} MB"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{int(seconds) + 1} s"
    return f"{int(seconds / 60) + 1} min"


def _snapshot(repo_id: str, patterns: list[str] | None) -> str:
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo_id, allow_patterns=patterns)
    except Exception as first:
        try:                                   # no internet: use what is already on the disk
            return snapshot_download(repo_id, allow_patterns=patterns, local_files_only=True)
        except Exception:
            raise first from None


def ensure(repo_id: str, say: Progress, label: str, patterns: list[str] | None = None) -> str:
    """Make sure the model is on disk and return its folder. `say(fraction, text)` reports 0..1."""
    total = remote_size(repo_id, patterns)
    try:
        start = _bytes_on_disk(repo_id)
    except Exception:
        start = 0
    if total and start >= total * 0.999:
        say(1.0, f"Loading {label} from your disk")
        return _snapshot(repo_id, patterns)

    say(0.0, f"Downloading {label}" + (f" ({_size(total)})" if total else "") + " ...")
    stop = threading.Event()
    began = time.time()

    def watch():
        while not stop.wait(0.5):
            try:
                done = _bytes_on_disk(repo_id)
                speed = max(0.0, done - start) / max(1e-6, time.time() - began)
                if total:
                    fraction = min(0.99, done / total)
                    left = f", about {_duration((total - done) / speed)} left" if speed > 1e5 else ""
                    say(fraction, f"Downloading {label}: {_size(done)} of {_size(total)} "
                                  f"({fraction:.0%}), {speed / 1024**2:.1f} MB/s{left}")
                else:
                    say(0.0, f"Downloading {label}: {_size(done)} so far, "
                             f"{speed / 1024**2:.1f} MB/s")
            except Exception:
                pass

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        return _snapshot(repo_id, patterns)
    finally:
        stop.set()
        thread.join(timeout=2)


WHISPER_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json",
                 "vocabulary.*"]


def whisper_repo(model_size: str) -> str:
    return model_size if "/" in model_size else f"Systran/faster-whisper-{model_size}"


def ensure_whisper(model_size: str, say: Progress) -> None:
    """Download the Whisper model with progress. Never fails: the worker downloads it otherwise."""
    try:
        ensure(whisper_repo(model_size), say, f"Whisper {model_size}", WHISPER_FILES)
    except Exception:
        pass
