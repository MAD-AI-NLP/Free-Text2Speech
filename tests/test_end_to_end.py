import json
import time

import numpy as np
import pytest

from freetext2speech import audio
from freetext2speech.cli import main


@pytest.fixture
def voice(tmp_path):
    sr = 24000
    tone = 0.4 * np.sin(2 * np.pi * 180 * np.arange(sr * 5) / sr)
    return audio.write_mp3(tmp_path / "voice.mp3", tone.astype(np.float32), sr)


STORY = "One chance. Their own army was the danger.\n\nThey waited in the forest all night."


def test_cli_creates_mp3_and_timestamps(tmp_path, voice):
    story = tmp_path / "story.txt"
    story.write_text(STORY, encoding="utf-8")
    out = tmp_path / "out" / "story.mp3"
    code = main(["generate", str(story), "-v", str(voice), "-o", str(out), "--engine", "demo",
                 "--auto-tag", "--i-have-permission"])
    assert code == 0
    data = json.loads(out.with_name("story_timestamps.json").read_text(encoding="utf-8"))
    decoded = len(audio.load_audio(out, 24000)) / 24000
    assert abs(decoded - data["duration"]) < 0.15
    assert [w["word"] for w in data["words"]] == STORY.split()
    assert all(a["end"] <= b["start"] for a, b in zip(data["sentences"], data["sentences"][1:]))
    assert data["sentences"][-1]["end"] <= data["duration"] + 0.001
    assert out.with_suffix(".srt").exists()
    assert out.with_name("story_sentences.csv").exists()


def test_cli_requires_permission(tmp_path, voice):
    assert main(["generate", "x.txt", "-v", str(voice), "--engine", "demo"]) == 2


def test_silent_voice_is_rejected(tmp_path):
    silent = audio.write_mp3(tmp_path / "s.mp3", np.zeros(24000 * 5, dtype=np.float32), 24000)
    with pytest.raises(audio.AudioError):
        audio.prepare_reference(silent, tmp_path / "ref.wav")


def test_web_flow_and_protections(tmp_path, voice):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from freetext2speech.web import create_app

    client = TestClient(create_app("demo", tmp_path / "web"))
    assert "Generate speech" in client.get("/").text
    assert "[" in client.post("/api/tag", json={"text": STORY}).json()["text"]

    form = {"text": STORY, "engine": "demo", "consent": "true"}

    def send(data=form, name="../../evil.mp3", **kw):
        return client.post("/api/jobs", data=data,
                           files={"voice": (name, voice.read_bytes(), "audio/mpeg")}, **kw)

    assert send({**form, "consent": "false"}).status_code == 400
    assert send(name="voice.exe").status_code == 400
    assert send(headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400

    job_id = send().json()["id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job
    full = client.get(f"/api/jobs/{job_id}/srt").text
    short = client.get(f"/api/jobs/{job_id}/srt?max_words=3")
    assert short.status_code == 200 and short.text.count("-->") > full.count("-->")
    assert max(len(b.split("\n", 2)[2].split()) for b in short.text.strip().split("\n\n")) <= 3
    assert client.get(f"/api/jobs/{job_id}/srt?max_words=999").status_code == 422
    for kind in ("mp3", "srt", "csv", "json", "tagged"):
        assert client.get(f"/api/jobs/{job_id}/{kind}").status_code == 200
    assert not list((tmp_path / "web" / job_id).glob("voice.*"))
    assert client.get(f"/api/jobs/{job_id}/voice").status_code == 404


def test_cli_rebuilds_srt_with_other_word_limit(tmp_path, voice):
    story = tmp_path / "story.txt"
    story.write_text(STORY, encoding="utf-8")
    out = tmp_path / "story.mp3"
    assert main(["generate", str(story), "-v", str(voice), "-o", str(out), "--engine", "demo",
                 "--max-words", "4", "--i-have-permission"]) == 0
    assert max(len(b.split("\n", 2)[2].split())
               for b in out.with_suffix(".srt").read_text().strip().split("\n\n")) <= 4
    assert main(["srt", str(tmp_path / "story_timestamps.json"), "--max-words", "2"]) == 0
    text = (tmp_path / "story_2w.srt").read_text()
    assert max(len(b.split("\n", 2)[2].split()) for b in text.strip().split("\n\n")) <= 2
    assert main(["srt", str(tmp_path / "story_timestamps.json"), "--max-words", "99"]) == 0
    with pytest.raises(SystemExit):
        main(["srt", str(tmp_path / "story_timestamps.json"), "--max-words", "101"])
