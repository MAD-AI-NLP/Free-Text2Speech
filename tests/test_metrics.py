import numpy as np
import pytest

from freetext2speech import audio, hub, metrics, timestamps
from freetext2speech.cli import main


def test_normalize_ignores_case_punctuation_and_number_spelling():
    assert metrics.normalize("It's 7 o'clock, Mr. Quill!") == ["its", "7", "oclock", "mr", "quill"]
    assert metrics.normalize("seven") == metrics.normalize("7")      # "seven" and "7" are not an error
    assert metrics.normalize("Hello,   WORLD") == ["hello", "world"]


def test_tags_are_not_part_of_the_script():
    assert metrics.script_text("[intense]\nOne chance.\n\n[calm]\nBreathe.") == "One chance. Breathe."


def test_wer_counts_each_kind_of_error():
    ref = "the cat sat on the mat".split()
    assert metrics.word_error_rate(ref, ref).wer == 0
    sub = metrics.word_error_rate(ref, "the cat sat on a mat".split())
    assert (sub.substitutions, sub.deletions, sub.insertions) == (1, 0, 0)
    assert sub.wer == pytest.approx(1 / 6)
    gone = metrics.word_error_rate(ref, "the cat on the mat".split())
    assert (gone.substitutions, gone.deletions, gone.insertions) == (0, 1, 0)
    extra = metrics.word_error_rate(ref, "the big cat sat on the mat".split())
    assert (extra.substitutions, extra.deletions, extra.insertions) == (0, 0, 1)
    assert metrics.word_error_rate(ref, []).wer == 1


def test_empty_script_is_an_error():
    with pytest.raises(ValueError):
        metrics.word_error_rate([], ["a"])


def test_cli_evaluate_and_threshold(tmp_path, monkeypatch, capsys):
    mp3 = audio.write_mp3(tmp_path / "a.mp3", np.zeros(16000, dtype=np.float32), 16000)
    script = tmp_path / "s.txt"
    script.write_text("[intense]\nOne chance. Their own army was the danger.", encoding="utf-8")
    heard = "One chance their own army was a danger".split()
    monkeypatch.setattr(hub, "ensure_whisper", lambda *a, **k: None)
    monkeypatch.setattr(timestamps, "transcribe", lambda *a, **k: (
        [{"text": w, "start": i, "end": i + .5} for i, w in enumerate(heard)], "cpu", ""))
    assert main(["evaluate", str(script), str(mp3), "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "Word error rate: 12.5%" in out and "script the" in out
    assert main(["evaluate", str(script), str(mp3), "--device", "cpu", "--max-wer", "5"]) == 3
    assert main(["evaluate", str(script), str(mp3), "--device", "cpu", "--max-wer", "20"]) == 0
