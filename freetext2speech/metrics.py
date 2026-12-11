"""Quality check: how well does the generated audio say the script?

The audio is transcribed with Whisper and compared with the script, word by word. The result is
the word error rate (WER): (substitutions + deletions + insertions) / words in the script.
Lower is better; 0 % means Whisper heard exactly the script.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import device as devices
from . import hub, timestamps
from .tags import parse_blocks


def normalize(text: str) -> list[str]:
    """Words as a speech recogniser would write them: lower case, no punctuation, "7" = "seven"."""
    return [piece for piece, _ in timestamps._pieces(text.split())]


def script_text(text: str) -> str:
    """The text that is actually spoken: tags removed."""
    return " ".join(block.text for block in parse_blocks(text))


@dataclass
class WerResult:
    wer: float
    words: int
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    examples: list = field(default_factory=list)      # [(script words, heard words), ...]


def word_error_rate(reference: list[str], hypothesis: list[str]) -> WerResult:
    """Word-level edit distance, with a count of each kind of error."""
    n, m = len(reference), len(hypothesis)
    if n == 0:
        raise ValueError("The script has no words to compare.")
    # cost[i][j] = fewest edits to turn reference[:i] into hypothesis[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            cost[i][j] = min(cost[i - 1][j - 1] + (not same), cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    subs = dels = ins = 0
    examples: list = []
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            if reference[i - 1] != hypothesis[j - 1]:
                subs += 1
                examples.append((reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            examples.append((reference[i - 1], ""))
            i -= 1
        else:
            ins += 1
            examples.append(("", hypothesis[j - 1]))
            j -= 1
    examples.reverse()
    return WerResult(wer=(subs + dels + ins) / n, words=n, substitutions=subs, deletions=dels,
                     insertions=ins, examples=examples)


def evaluate(script: str, audio_path: str | Path, language: str = "english",
             whisper_model: str = "small", device: str = "auto") -> WerResult:
    """Transcribe `audio_path` and compare it with `script` (tags are ignored)."""
    hub.ensure_whisper(whisper_model, lambda f, m: None)
    words, _, _ = timestamps.transcribe(Path(audio_path), whisper_model, language,
                                        devices.resolve(device))
    reference = normalize(script_text(script))
    heard = normalize(" ".join(w["text"] for w in words))
    return word_error_rate(reference, heard)


def summary(result: WerResult, limit: int = 12) -> str:
    lines = [f"Word error rate: {result.wer:.1%}  ({result.words} script words: "
             f"{result.substitutions} wrong, {result.deletions} missing, "
             f"{result.insertions} extra)"]
    shown = [e for e in result.examples if e[0] != e[1]][:limit]
    for script_word, heard in shown:
        lines.append(f"  script {script_word or '-':<18} heard {heard or '-'}")
    if len(result.examples) > limit:
        lines.append(f"  ... and {len(result.examples) - limit} more")
    return "\n".join(lines)

