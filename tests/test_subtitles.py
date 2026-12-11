import json
import time

import numpy as np
import pytest

from freetext2speech import audio, hub, subtitles, timestamps
from freetext2speech.cli import main

SPEECH = ("Wireless telecommunications transformed international correspondence dramatically "
          "throughout the nineteen twenties and many remarkable inventors contributed enormously").split()


def fake_words(texts=SPEECH, step=0.4):
    return [{"text": w, "start": i * step, "end": i * step + 0.3} for i, w in enumerate(texts)]


@pytest.fixture
def mp3(tmp_path):
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(sr * 8) / sr)
    return audio.write_mp3(tmp_path / "talk.mp3", tone.astype(np.float32), sr)


@pytest.fixture
def fake_whisper(monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "ensure_whisper", lambda *a, **k: None)

    def fake(path, model, language, device):
        calls.append((model, language, device))
        return fake_words(), "cpu", ""
    monkeypatch.setattr(timestamps, "transcribe", fake)
    return calls


def words_for_cues(words):
    return [{"text": w["text"], "start": w["start"], "end": w["end"], "unit": 0} for w in words]


def test_parse_max_words():
    assert timestamps.parse_max_words("auto") == 0
    assert timestamps.parse_max_words("0") == 0
    assert timestamps.parse_max_words(" 7 ") == 7
    assert timestamps.parse_max_words(100) == 100
    for bad in ("-1", "101", "abc", "2.5", ""):
        with pytest.raises(ValueError):
            timestamps.parse_max_words(bad)


@pytest.mark.parametrize("n", [1, 2, 5, 12])
def test_custom_word_limit_is_respected_even_for_long_words(n):
    cues = timestamps.build_cues(words_for_cues(fake_words()), max_words=n)
    sizes = [len(c["text"].split()) for c in cues]
    assert max(sizes) == n                     # not cut earlier by the character limit
    assert sum(sizes) == len(SPEECH)


def test_automatic_mode_still_uses_character_limit():
    cues = timestamps.build_cues(words_for_cues(fake_words()), max_words=0)
    assert all(len(line) <= 42 or " " not in line for c in cues for line in c["text"].split("\n"))


def test_language_codes():
    assert timestamps.language_code("auto") == ""
    assert timestamps.language_code("French") == "fr"
    assert timestamps.language_code("ar") == "ar"
    assert timestamps.language_code("klingon language") == ""


def test_subtitles_from_audio(tmp_path, mp3, fake_whisper):
    result = subtitles.subtitles_from_audio(mp3, tmp_path / "out", language="french", max_words=4)
    assert fake_whisper == [("small", "french", "cpu")]
    assert result.srt.read_text(encoding="utf-8").count("-->") >= len(SPEECH) // 4
    data = json.loads(result.json.read_text(encoding="utf-8"))
    assert [w["word"] for w in data["words"]] == SPEECH
    assert result.duration == pytest.approx(8, abs=0.2)
    # rebuilding with another length works from the JSON
    assert "-->" in timestamps.srt_from_json(result.json, 0)


def test_no_speech_is_an_error(tmp_path, mp3, monkeypatch):
    monkeypatch.setattr(hub, "ensure_whisper", lambda *a, **k: None)
    monkeypatch.setattr(timestamps, "transcribe", lambda *a, **k: ([], "cpu", ""))
    with pytest.raises(ValueError, match="No speech"):
        subtitles.subtitles_from_audio(mp3, tmp_path)


def test_cli_transcribe_and_srt(tmp_path, mp3, fake_whisper, capsys):
    out = tmp_path / "o" / "talk.srt"
    assert main(["transcribe", str(mp3), "-o", str(out), "--max-words", "3", "--device", "cpu"]) == 0
    assert out.exists() and out.with_name("talk_timestamps.json").exists()
    longest = max(len(b.split("\n", 2)[2].split()) for b in out.read_text("utf-8").strip().split("\n\n"))
    assert longest <= 3
    assert main(["srt", str(out.with_name("talk_timestamps.json")), "--max-words", "auto"]) == 0
    assert out.with_name("talk_auto.srt").exists()
    assert main(["srt", str(out.with_name("talk_timestamps.json")), "--max-words", "6"]) == 0
    assert out.with_name("talk_6w.srt").exists()


def test_cli_rejects_bad_max_words(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["srt", "x_timestamps.json", "--max-words", "500"])


def test_cli_generate_default_is_eight_words(tmp_path):
    from freetext2speech.cli import build_parser
    args = build_parser().parse_args(["generate", "s.txt", "-v", "v.mp3"])
    assert args.max_words == 8


def test_web_transcribe_flow(tmp_path, mp3, fake_whisper):
    from fastapi.testclient import TestClient

    from freetext2speech.web import create_app
    client = TestClient(create_app("demo", tmp_path / "web"))
    bad = client.post("/api/transcribe", files={"audio": ("x.txt", b"hello")})
    assert bad.status_code == 400
    r = client.post("/api/transcribe", files={"audio": ("talk.mp3", mp3.read_bytes())},
                    data={"language": "auto", "model": "small"})
    assert r.status_code == 200
    job_id = r.json()["id"]
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert job["kind"] == "transcribe" and job["sentences"]
    assert not list((tmp_path / "web" / job_id).glob("audio.*"))      # upload is not kept
    one = client.get(f"/api/jobs/{job_id}/srt?max_words=1")
    assert one.status_code == 200 and "_1w.srt" in one.headers["content-disposition"]
    auto = client.get(f"/api/jobs/{job_id}/srt?max_words=0")
    assert "_auto.srt" in auto.headers["content-disposition"]
    assert client.get(f"/api/jobs/{job_id}/srt?max_words=101").status_code == 422
    assert client.get(f"/api/jobs/{job_id}/srt").status_code == 200
    assert client.get(f"/api/jobs/{job_id}/mp3").status_code == 404
