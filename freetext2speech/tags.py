"""Delivery tags such as [intense]: parsing, automatic tagging and style presets.

Tags are never read aloud. A tag applies to all the text after it, until the next tag.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z _-]{0,30})\]")


@dataclass(frozen=True)
class Style:
    speed: float = 1.0          # tempo, pitch preserved (all engines)
    gain_db: float = 0.0        # loudness relative to the other blocks (all engines)
    pause: float = 0.30         # seconds of silence between sentences (all engines)
    exaggeration: float = 0.5   # Chatterbox only
    cfg_weight: float = 0.5     # Chatterbox only


STYLES: dict[str, Style] = {
    "neutral":    Style(),
    "intense":    Style(1.04, 1.5, 0.30, 0.80, 0.35),
    "serious":    Style(0.96, 0.0, 0.40, 0.40, 0.50),
    "urgent":     Style(1.10, 1.5, 0.18, 0.75, 0.40),
    "calm":       Style(0.94, -2.0, 0.45, 0.30, 0.50),
    "sad":        Style(0.92, -2.0, 0.55, 0.45, 0.40),
    "mysterious": Style(0.93, -2.0, 0.55, 0.50, 0.35),
    "excited":    Style(1.07, 1.0, 0.22, 0.85, 0.40),
    "dramatic":   Style(0.95, 1.0, 0.55, 0.80, 0.30),
    "hopeful":    Style(1.00, 0.0, 0.35, 0.60, 0.45),
}

# Keywords for the offline auto-tagger (English). Order breaks ties.
KEYWORDS: dict[str, str] = {
    "urgent": r"hurry|now|quick(ly)?|urgent|immediately|running out|before it|too late|deadline|"
              r"last chance|one chance|must act|racing",
    "intense": r"war|battle|attack\w*|artillery|shells?|bomb\w*|fire[d]?|blood\w*|fight\w*|"
               r"danger\w*|enem(y|ies)|soldiers?|trapped|surviv\w*|explo\w*|invasion\w*|rained down",
    "sad": r"died|death|dead|lost|loss|grief|mourn\w*|tears?|tragic\w*|famine|suffer\w*|alone|farewell",
    "mysterious": r"mystery|mysterious|secret\w*|hidden|unknown|nobody (knew|could)|vanish\w*|"
                  r"disappear\w*|strange|legend\w*|whisper\w*",
    "serious": r"surrounded|exhausted|desperate|cut off|government|crisis|collaps\w*|defeat\w*|"
               r"however|behind \w+ lines|politic\w*|law|warning",
    "excited": r"amazing|incredible|astonishing|discover\w*|finally|victory|won|triumph\w*|extraordinary",
    "hopeful": r"hope\w*|rescue\w*|saved|rebuil\w*|return\w*|dawn|new beginning|peace|free(dom)?",
    "calm": r"quiet\w*|calm\w*|gentle|gently|peaceful\w*|slowly|morning|village|river|garden",
}
_KEYWORD_RE = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in KEYWORDS.items()}


@dataclass
class Block:
    tag: str
    text: str


def style_for(tag: str) -> Style:
    """Unknown (hand-written) tags are accepted and read with the neutral style."""
    return STYLES.get(tag.strip().lower(), STYLES["neutral"])


def paragraphs(text: str) -> list[str]:
    """Paragraphs are separated by line breaks."""
    return [" ".join(p.split()) for p in text.splitlines() if p.strip()]


def parse_blocks(text: str) -> list[Block]:
    """Split text into (tag, paragraph) blocks."""
    blocks: list[Block] = []
    tag = "neutral"
    for para in paragraphs(text):
        parts = TAG_RE.split(para)            # text, tag, text, tag, text ...
        for i, part in enumerate(parts):
            if i % 2:
                tag = part.strip().lower()
            elif part.strip():
                blocks.append(Block(tag, part.strip()))
    return blocks


def strip_tags(text: str) -> str:
    lines = (re.sub(r"[ \t]{2,}", " ", TAG_RE.sub("", ln)).strip() for ln in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def guess_tag(paragraph: str) -> str:
    scores = {tag: len(rx.findall(paragraph)) for tag, rx in _KEYWORD_RE.items()}
    best = max(scores, key=lambda t: scores[t])    # first one wins a tie
    return best if scores[best] else "neutral"


def _render(pairs: list[tuple[str, str]]) -> str:
    """Write a tag line only when the delivery changes."""
    out, previous = [], None
    for tag, para in pairs:
        out.append(para if tag == previous else f"[{tag}]\n{para}")
        previous = tag
    return "\n\n".join(out)


def ollama_labels(paras: list[str], model: str, host: str) -> list[str]:
    """Ask a local Ollama model for ONE label per paragraph. It never rewrites the story."""
    labels = []
    for para in paras:
        payload = {
            "model": model, "stream": False, "options": {"temperature": 0},
            "format": {"type": "object", "required": ["tag"],
                       "properties": {"tag": {"enum": list(STYLES)}}},
            "messages": [{"role": "user", "content":
                          "Choose how a narrator should deliver this paragraph. "
                          f"Reply in JSON with one tag from: {', '.join(STYLES)}.\n\n{para}"}],
        }
        req = urllib.request.Request(f"{host}/api/chat", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as res:
            tag = json.loads(json.loads(res.read())["message"]["content"]).get("tag", "")
        labels.append(tag if tag in STYLES else "neutral")
    return labels


def auto_tag(text: str, method: str = "rules", ollama_model: str = "qwen2.5:3b",
             ollama_host: str = "http://localhost:11434") -> str:
    """Return the story with one tag per change of mood. Existing tags are replaced.

    method: "rules" (offline, instant, English keywords) or "ollama" (local LLM).
    """
    paras = paragraphs(strip_tags(text))
    if method == "rules":
        labels = [guess_tag(p) for p in paras]
    elif method == "ollama":
        labels = ollama_labels(paras, ollama_model, ollama_host)
    else:
        raise ValueError(f"Unknown auto-tag method: {method}")
    return _render(list(zip(labels, paras)))
