"""Timestamps: word alignment, sentences, subtitle cues, SRT / CSV / JSON.

The displayed text is always YOUR script; Whisper only
provides timings. Alignment runs chunk by chunk, so an error can never drift past the
chunk where it happens (chunk start/end times are known exactly from the synthesis).
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from . import whisper_worker

ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "sr.", "jr.", "e.g.", "i.e."}
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _norm_piece(s: str) -> str:
    n = re.sub(r"[\W_]+", "", s.lower())
    return _NUMBER_WORDS.get(n, n)


def _pieces(texts):
    out = []
    for idx, text in enumerate(texts):
        for part in re.split(r"[-‐-―/]+", text):
            norm = _norm_piece(part)
            if norm:
                out.append((norm, idx))
    return out


def _spread(words: list[str], left: float, right: float) -> list[tuple[float, float]]:
    """Share a time span between words according to their length."""
    weights = [len(_norm_piece(w)) + 1 for w in words]
    total, t, spans = sum(weights) or 1, left, []
    for weight in weights:
        step = (right - left) * weight / total
        spans.append((t, t + step))
        t += step
    return spans


def align_chunk(tokens: list[str], asr: list[dict], start: float, end: float) -> tuple[list, int]:
    """Time every script word inside [start, end].

    Returns (spans, number of words matched with Whisper). Unmatched words are interpolated.
    """
    n = len(tokens)
    if not asr:
        return _spread(tokens, start, end), 0
    sp, wp = _pieces(tokens), _pieces([w["text"] for w in asr])
    matcher = difflib.SequenceMatcher(None, [p[0] for p in sp], [p[0] for p in wp], autojunk=False)
    spans: list = [None] * n
    for i, j, size in matcher.get_matching_blocks():
        for k in range(size):
            si, word = sp[i + k][1], asr[wp[j + k][1]]
            a = min(end, max(start, word["start"]))
            b = min(end, max(a, word["end"]))
            spans[si] = (a, b) if spans[si] is None else (min(spans[si][0], a), max(spans[si][1], b))
    matched = sum(s is not None for s in spans)

    last = start
    for k in range(n):
        if spans[k] is not None:
            a = max(spans[k][0], last)
            spans[k] = (a, max(spans[k][1], a))
            last = a
    i = 0
    while i < n:
        if spans[i] is not None:
            i += 1
            continue
        j = i
        while j < n and spans[j] is None:
            j += 1
        left = spans[i - 1][1] if i else start
        right = max(left, spans[j][0] if j < n else end)
        spans[i:j] = _spread(tokens[i:j], left, right)
        i = j
    return spans, matched


def time_words(chunks: list[dict], asr: list[dict] | None = None) -> tuple[list[dict], float | None]:
    """chunks: [{text, tag, start, end, unit}]. Returns (words, share matched or None)."""
    words, matched = [], 0
    for chunk in chunks:
        tokens = chunk["text"].split()
        heard = [w for w in (asr or [])
                 if chunk["start"] - 0.1 <= (w["start"] + w["end"]) / 2 <= chunk["end"] + 0.1]
        spans, hits = align_chunk(tokens, heard, chunk["start"], chunk["end"])
        matched += hits
        words += [{"text": t, "start": a, "end": b, "unit": chunk["unit"], "tag": chunk["tag"]}
                  for t, (a, b) in zip(tokens, spans)]
    return words, (matched / max(1, len(words))) if asr is not None else None


LANGUAGE_CODES = {"english": "en", "french": "fr", "german": "de", "italian": "it",
                  "spanish": "es", "portuguese": "pt", "dutch": "nl", "chinese": "zh",
                  "japanese": "ja", "korean": "ko", "russian": "ru", "arabic": "ar",
                  "turkish": "tr", "hindi": "hi", "polish": "pl", "ukrainian": "uk",
                  "swedish": "sv"}


def language_code(language: str) -> str:
    """Whisper language code for a name ("french") or a code ("fr"). "" means detect it."""
    name = (language or "").strip().lower()
    if name in ("", "auto"):
        return ""
    return LANGUAGE_CODES.get(name, name if re.fullmatch(r"[a-z]{2,3}", name) else "")


MAX_WORDS_LIMIT = 100
DEFAULT_MAX_WORDS = 8


def parse_max_words(value) -> int:
    """Words per subtitle: a number from 1 to 100, or "auto" / 0 for automatic (returns 0)."""
    text = str(value).strip().lower()
    if text in ("auto", "automatic", "0"):
        return 0
    try:
        number = int(text)
    except ValueError:
        raise ValueError('Words per subtitle must be a number from 1 to '
                         f'{MAX_WORDS_LIMIT}, or "auto".') from None
    if not 1 <= number <= MAX_WORDS_LIMIT:
        raise ValueError(f"Words per subtitle must be between 1 and {MAX_WORDS_LIMIT}, or auto.")
    return number


def _run_worker(audio_path: Path, model_size: str, language: str, device: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "words.json"
        proc = subprocess.run(
            [sys.executable, "-m", "freetext2speech.whisper_worker", str(Path(audio_path).resolve()),
             model_size, language_code(language), device, str(out)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=whisper_worker.child_env())
        if proc.returncode or not out.is_file():
            tail = (proc.stderr or "").strip().splitlines()
            raise RuntimeError(tail[-1] if tail else f"Whisper stopped (code {proc.returncode})")
        return json.loads(out.read_text(encoding="utf-8"))


def transcribe(audio_path: Path, model_size: str = "small", language: str = "english",
               device: str = "cpu") -> tuple[list[dict], str, str]:
    """Word timestamps with faster-whisper.

    Returns (words, device used, warning). A failure on the GPU is retried on the CPU.
    """
    if device.startswith("cuda"):
        try:
            return _run_worker(audio_path, model_size, language, device), device, ""
        except RuntimeError as exc:
            words = _run_worker(audio_path, model_size, language, "cpu")
            return words, "cpu", f"Whisper could not use the GPU, so it ran on CPU. ({exc})"
    return _run_worker(audio_path, model_size, language, "cpu"), "cpu", ""


def _ends_sentence(tok: str) -> bool:
    return bool(re.search(r"[.!?…。！？]+[\"'”’)\]]*$", tok)) \
        and tok.lower() not in ABBREVIATIONS


def build_sentences(words: list[dict]) -> list[dict]:
    sentences, current = [], []

    def flush():
        if current:
            sentences.append({"start": round(current[0]["start"], 3),
                              "end": round(current[-1]["end"], 3), "tag": current[0]["tag"],
                              "text": " ".join(w["text"] for w in current)})
            current.clear()

    for w in words:
        if current and w["unit"] != current[-1]["unit"]:
            flush()
        current.append(w)
        if _ends_sentence(w["text"]):
            flush()
    flush()
    return sentences


def wrap_lines(text: str, max_chars: int, max_lines: int) -> str:
    if len(text) <= max_chars:
        return text
    n = max(1, min(max_lines, -(-len(text) // max_chars)))
    width = -(-len(text) // n)
    while True:
        lines = textwrap.wrap(text, width=width, break_long_words=False)
        if len(lines) <= n or width >= len(text):
            return "\n".join(lines)
        width += 1


def build_cues(words, max_chars=42, max_lines=2, max_dur=6.0, min_dur=0.8,
               min_sentence_chars=30, audio_end=None, max_words=0):
    """Group timed words into readable, non-overlapping subtitle cues.

    max_words: most words in one cue. 0 = automatic: cues follow sentences, pauses and the
    line length limits. With a number, the line length limit is not used (long cues are wrapped
    into two balanced lines), so 12 really means up to 12 words.
    """
    cues, current = [], []

    def flush():
        if current:
            cues.append({"start": current[0]["start"], "end": current[-1]["end"],
                         "text": " ".join(w["text"] for w in current)})
            current.clear()

    for w in words:
        if current:
            candidate = " ".join(x["text"] for x in current) + " " + w["text"]
            if ((max_words and len(current) >= max_words)
                    or (not max_words
                        and len(textwrap.wrap(candidate, max_chars, break_long_words=False)) > max_lines)
                    or w["end"] - current[0]["start"] > max_dur
                    or w["unit"] != current[-1]["unit"]
                    or w["start"] - current[-1]["end"] > 0.8):
                flush()
        current.append(w)
        length = len(" ".join(x["text"] for x in current))
        if _ends_sentence(w["text"]) and (length >= min_sentence_chars or max_words):
            flush()
        elif re.search(r"[,;:–—]$", w["text"]) and length >= max_chars:
            flush()
    flush()

    for k, cue in enumerate(cues):
        following = cues[k + 1]["start"] if k + 1 < len(cues) else (audio_end or cue["end"] + min_dur)
        cue["end"] = min(max(cue["end"], min(cue["start"] + min_dur, following - 0.02)), following)
        if cue["end"] <= cue["start"]:
            cue["end"] = cue["start"] + 0.02
        cue["text"] = wrap_lines(cue["text"], max_chars, max_lines)
    return cues


def srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_text(words: list[dict], duration: float, max_words: int = 0) -> str:
    cues = build_cues(words, audio_end=duration, max_words=max_words)
    return "\n".join(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n"
                     for i, c in enumerate(cues, 1))


def srt_from_json(json_path: Path, max_words: int = 0) -> str:
    """Rebuild subtitles from a *_timestamps.json file: no need to generate the audio again."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    words = [{"text": w["word"], "start": w["start"], "end": w["end"], "unit": w.get("unit", 0)}
             for w in data["words"]]
    return srt_text(words, data["duration"], max_words)


def write_outputs(base: Path, words: list[dict], duration: float, meta: dict,
                  max_words: int = 0) -> dict[str, Path]:
    """Write <base>.srt, <base>_sentences.csv and <base>_timestamps.json."""
    sentences = build_sentences(words)
    paths = {"srt": base.with_name(base.name + ".srt"),
             "csv": base.with_name(base.name + "_sentences.csv"),
             "json": base.with_name(base.name + "_timestamps.json")}
    paths["srt"].write_text(srt_text(words, duration, max_words), encoding="utf-8")
    with open(paths["csv"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "start_s", "end_s", "duration_s", "start_srt", "tag", "text"])
        for i, s in enumerate(sentences, 1):
            writer.writerow([i, f"{s['start']:.2f}", f"{s['end']:.2f}",
                             f"{s['end'] - s['start']:.2f}", srt_time(s["start"]), s["tag"], s["text"]])
    paths["json"].write_text(json.dumps({
        **meta, "duration": round(duration, 3), "sentences": sentences,
        "words": [{"word": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3),
                   "unit": w["unit"]}
                  for w in words]}, ensure_ascii=False, indent=1), encoding="utf-8")
    return paths
