"""Audio helpers built on ffmpeg + numpy."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


class AudioError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    """System ffmpeg if present, otherwise the binary shipped with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise AudioError("ffmpeg not found. Install ffmpeg or `pip install imageio-ffmpeg`.") from exc


def _run(args: list[str], data: bytes | None = None) -> bytes:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *args],
                          input=data, capture_output=True)
    if proc.returncode:
        raise AudioError(proc.stderr.decode(errors="replace").strip()[-500:] or "ffmpeg failed")
    return proc.stdout


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    """Decode any audio file to mono float32 at `sr` Hz."""
    path = Path(path).resolve()
    if not path.is_file():
        raise AudioError(f"Audio file not found: {path}")
    raw = _run(["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"])
    return np.frombuffer(raw, dtype=np.float32).copy()


def _pcm16(wav: np.ndarray) -> bytes:
    return (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def _raw_input(sr: int) -> list[str]:
    return ["-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0"]


def write_wav(path: str | Path, wav: np.ndarray, sr: int) -> Path:
    _run(["-y", *_raw_input(sr), str(path)], _pcm16(wav))
    return Path(path)


def write_mp3(path: str | Path, wav: np.ndarray, sr: int, bitrate: str = "192k") -> Path:
    _run(["-y", *_raw_input(sr), "-codec:a", "libmp3lame", "-b:a", bitrate, "-f", "mp3", str(path)],
         _pcm16(wav))
    return Path(path)


def change_speed(wav: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Change tempo without changing pitch."""
    if abs(speed - 1.0) < 0.005 or not len(wav):
        return wav
    speed = min(2.0, max(0.5, speed))
    raw = _run(["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                "-filter:a", f"atempo={speed:.3f}", "-f", "f32le", "pipe:1"],
               wav.astype("<f4").tobytes())
    return np.frombuffer(raw, dtype=np.float32).copy()


def compress_silence(w: np.ndarray, sr: int, max_silence: float = 1.0, edge_silence: float = 0.05,
                     threshold_db: float = -40.0, frame_ms: int = 20) -> np.ndarray:
    """Shorten long silences.

    Start/end of the clip are cut to `edge_silence` s, silences inside it to `max_silence` s.
    "Silent" means more than |threshold_db| dB below the loudest point of the clip.
    """
    w = np.asarray(w, dtype=np.float32).reshape(-1)
    hop = max(1, int(sr * frame_ms / 1000))
    n = len(w) // hop
    if n == 0:
        return w
    frames = w[:n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    peak = float(np.max(np.abs(w))) or 1.0
    silent = rms < max(peak * 10 ** (threshold_db / 20), 0.002)
    edge_f, max_f = int(edge_silence * 1000 / frame_ms), int(max_silence * 1000 / frame_ms)

    keep = np.ones(n, dtype=bool)
    i = 0
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if i == 0 and j == n:
            keep[edge_f:] = False
        elif i == 0:
            if j - i > edge_f:
                keep[i:j - edge_f] = False
        elif j == n:
            if j - i > edge_f:
                keep[i + edge_f:j] = False
        elif j - i > max_f:
            head = max_f // 2
            keep[i + head:j - (max_f - head)] = False
        i = j
    tail = w[n * hop:] if keep[-1] else w[:0]
    return np.concatenate([frames[keep].reshape(-1), tail])


def prepare_reference(path: str | Path, out_wav: str | Path, sr: int = 24000,
                      max_seconds: float = 30.0) -> tuple[Path, float, list[str]]:
    """Clean the speaker sample: mono WAV, edges trimmed, peak normalised, at most 30 s."""
    wav = load_audio(path, sr)
    wav = compress_silence(wav, sr, max_silence=1.0, edge_silence=0.12, threshold_db=-45.0)
    wav = wav[:int(max_seconds * sr)]
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    duration = len(wav) / sr
    if duration < 2.0 or peak < 0.01:
        raise AudioError(f"The voice sample has only {duration:.1f}s of audible sound. "
                         "Upload at least 3 s of clear speech (5-15 s is better).")
    warnings = []
    if duration < 4.5:
        warnings.append(f"Voice sample is short ({duration:.1f}s). 5-15 s usually clones better.")
    return write_wav(out_wav, wav / peak * 0.9, sr), duration, warnings
