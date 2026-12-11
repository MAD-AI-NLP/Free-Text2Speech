"""story text + voice sample -> MP3 + timestamps."""
from __future__ import annotations

import importlib.util
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio, hub, timestamps
from . import device as devices
from .engines import Engine, EngineError
from .tags import auto_tag, parse_blocks, style_for

PARAGRAPH_PAUSE = 0.65
MAX_INNER_SILENCE = 1.0

Progress = Callable[[float, str], None]

# a sentence ends with punctuation (plus any closing quotes) followed by a space or the end
SENTENCE_RE = re.compile(r".+?(?:[.!?\u2026]+[\"'\u201d\u2019)\]]*(?=\s|$)|[。！？]|$)", re.S)


@dataclass
class Options:
    auto_tag: bool = False
    tag_method: str = "rules"
    ollama_model: str = "qwen2.5:3b"
    timing: str = "auto"            # auto | whisper | estimate
    whisper_model: str = "small"
    max_words: int = timestamps.DEFAULT_MAX_WORDS   # most words per subtitle (0 = automatic)
    whisper_device: str = "auto"    # auto (same GPU as the voice model) | cuda | cpu
    ref_text: str = ""              # Qwen only


@dataclass
class Result:
    mp3: Path
    srt: Path
    csv: Path
    json: Path
    tagged: Path
    duration: float
    timing: str
    engine: str = ""
    device: str = "cpu"
    gpu_name: str = ""
    seconds: float = 0.0            # time spent, to compare GPU and CPU
    sentences: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def split_sentences(text: str, max_chars: int) -> list[str]:
    """One chunk per sentence, so every sentence boundary has an exact timestamp.

    Very short sentences are merged with a neighbour (TTS models handle them badly),
    and very long ones are split at punctuation, then at spaces.
    """
    parts = [p for p in SENTENCE_RE.findall(text) if p.strip()]
    # keep abbreviations ("Mr. Quill") together
    joined: list[str] = []
    for part in (p.strip() for p in parts):
        if joined and joined[-1].split()[-1].lower() in timestamps.ABBREVIATIONS:
            joined[-1] += " " + part
        else:
            joined.append(part)

    pieces: list[str] = []
    for sentence in joined:
        while len(sentence) > max_chars:
            window = sentence[:max_chars + 1]
            cut = max(window.rfind(c) for c in ",;:")
            if cut < max_chars // 3:
                cut = window.rfind(" ") - 1
            if cut < 1:
                cut = max_chars - 1
            pieces.append(sentence[:cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        if sentence:
            pieces.append(sentence)

    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) < 15 and len(merged[-1]) + len(piece) < max_chars:
            merged[-1] += " " + piece
        else:
            merged.append(piece)
    return merged


def plan_chunks(text: str, max_chars: int) -> list[dict]:
    chunks = []
    for unit, block in enumerate(parse_blocks(text)):
        for piece in split_sentences(block.text, max_chars):
            if re.search(r"\w", piece):
                chunks.append({"text": piece, "tag": block.tag, "unit": unit})
    return chunks


def _speak(engine: Engine, text: str, style, index: int, warnings: list) -> np.ndarray:
    """Synthesize one chunk. Retry if the model rambles or loops (seen with cloned voices)."""
    limit = max(6.0, len(text) / 8.0)
    best = None
    for attempt in range(3):
        engine.reseed(index + attempt * 10_000)
        wav = engine.synthesize(text, style)
        wav = audio.compress_silence(wav, engine.sample_rate, max_silence=MAX_INNER_SILENCE)
        if len(wav) and (best is None or len(wav) < len(best)):
            best = wav
        if best is not None and len(best) / engine.sample_rate <= limit:
            return best
    if best is None:
        raise EngineError(f"The model produced no audio for: {text[:80]!r}")
    warnings.append(f"Listen to this sentence, it is unusually long: {text[:80]!r}")
    return best


def narrate(text: str, voice: str | Path, engine: Engine, out_dir: str | Path,
            name: str = "story", options: Options | None = None,
            progress: Progress | None = None) -> Result:
    """Run the whole pipeline. `engine` may already be loaded (the web app reuses it)."""
    opt = options or Options()
    say = progress or (lambda fraction, message: None)
    if opt.auto_tag:
        text = auto_tag(text, opt.tag_method, opt.ollama_model)
    chunks = plan_chunks(text, engine.max_chars)
    if not chunks:
        raise ValueError("There is no text to read.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    started = time.perf_counter()
    engine.notes.clear()

    def whisper(path, at=0.9):
        hub.ensure_whisper(opt.whisper_model, lambda f, m: say(at + 0.02 * f, m))
        wanted = opt.whisper_device
        if wanted == "auto":
            # follow the voice model: use its GPU if it is on one, else the CPU
            target = engine.device if engine.device.startswith("cuda") else "cpu"
        else:
            target = devices.resolve(wanted)
        words, used, note = timestamps.transcribe(path, opt.whisper_model, engine.language, target)
        if note and note not in warnings:
            warnings.append(note)
        return words, used

    with tempfile.TemporaryDirectory() as tmp:
        say(0.01, "Preparing the voice sample")
        ref_wav, _, notes = audio.prepare_reference(voice, Path(tmp) / "voice.wav")
        warnings += notes
        if engine.model is None:
            say(0.02, f"Loading {engine.label} (the first run downloads the model)")
            engine.progress = lambda f, m: say(0.02 + 0.26 * f, m)
            engine.load()
        where = f"GPU: {engine.gpu_name}" if engine.device.startswith("cuda") else "CPU"
        say(0.28, f"{engine.label} is running on {where}")
        ref_text = opt.ref_text.strip()
        if engine.wants_transcript and not ref_text:
            if importlib.util.find_spec("faster_whisper") is None:
                warnings.append("No transcript of the voice sample, so voice similarity is lower.")
            else:
                say(0.29, "Writing down the words in the voice sample")
                try:
                    ref_text = " ".join(w["text"] for w in whisper(ref_wav, 0.29)[0])
                    warnings.append("Words heard in the voice sample (if wrong, type the correct "
                                    f"ones as the transcript and run again): {ref_text!r}")
                except Exception as exc:
                    warnings.append(f"Could not transcribe the voice sample ({exc}). "
                                    "Voice similarity is lower.")
        say(0.30, "Cloning the voice")
        engine.set_voice(ref_wav, ref_text)

        pieces: list[np.ndarray] = []
        position = 0
        for i, chunk in enumerate(chunks):
            say(0.32 + 0.53 * i / len(chunks), f"Narrating sentence {i + 1} of {len(chunks)}")
            style = style_for(chunk["tag"])
            wav = _speak(engine, chunk["text"], style, i, warnings)
            sr = engine.sample_rate
            wav = audio.change_speed(wav, sr, style.speed) * 10 ** (style.gain_db / 20)
            if pieces:
                new_paragraph = chunk["unit"] != chunks[i - 1]["unit"]
                gap = np.zeros(int(sr * (PARAGRAPH_PAUSE if new_paragraph else style.pause)),
                               dtype=np.float32)
                pieces.append(gap)
                position += len(gap)
            chunk["start"] = position / sr
            pieces.append(wav.astype(np.float32))
            position += len(wav)
            chunk["end"] = position / sr

    sr = engine.sample_rate
    full = np.concatenate(pieces)
    full = full / (float(np.max(np.abs(full))) or 1.0) * 0.95     # keeps relative loudness
    duration = len(full) / sr

    say(0.86, "Writing the MP3")
    mp3 = audio.write_mp3(out_dir / f"{name}.mp3", full, sr)

    asr, mode, whisper_used = None, "estimate", ""
    use_whisper = opt.timing == "whisper" or (
        opt.timing == "auto" and engine.name != "demo"
        and importlib.util.find_spec("faster_whisper") is not None)
    if use_whisper:
        say(0.89, "Timing the words with Whisper")
        try:
            asr, whisper_used = whisper(mp3, 0.89)
            mode = "whisper"
        except Exception as exc:                       # the MP3 must not be lost
            warnings.append(f"Whisper timing failed ({exc}). Using estimated word times.")

    words, coverage = timestamps.time_words(chunks, asr)
    if coverage is not None and coverage < 0.8:
        warnings.append(f"Only {coverage:.0%} of the script words were recognised in the audio. "
                        "Listen for skipped or garbled sentences.")
    seconds = time.perf_counter() - started
    outputs = timestamps.write_outputs(out_dir / name, words, duration, {
        "engine": engine.name, "model": engine.label, "device": engine.device,
        "gpu": engine.gpu_name, "word_timing": mode, "whisper_device": whisper_used,
        "processing_seconds": round(seconds, 1)}, opt.max_words)
    warnings += engine.notes
    tagged = out_dir / f"{name}_tagged.txt"
    tagged.write_text(text.strip() + "\n", encoding="utf-8")
    say(1.0, "Done")
    return Result(engine=engine.label, device=engine.device, gpu_name=engine.gpu_name,
                  seconds=seconds, mp3=mp3, tagged=tagged, duration=duration, timing=mode, warnings=warnings,
                  sentences=timestamps.build_sentences(words), **outputs)
