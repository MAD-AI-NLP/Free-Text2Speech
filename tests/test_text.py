from freetext2speech import tags, timestamps
from freetext2speech.pipeline import plan_chunks, split_sentences


def test_tags_persist_and_are_not_spoken():
    chunks = plan_chunks("[intense]\n\nThey were trapped by shells.\nNo help came at all.\n"
                         "[serious] The forest was silent that night.", 300)
    assert [c["tag"] for c in chunks] == ["intense", "intense", "serious"]
    assert not any("[" in c["text"] for c in chunks)


def test_auto_tag_keeps_the_story_and_is_repeatable():
    story = ("Heavy artillery shells rained down on the soldiers.\n\n"
             "Surrounded and exhausted, they grew desperate.")
    tagged = tags.auto_tag(story)
    assert tagged.startswith("[intense]") and "[serious]" in tagged
    assert tags.strip_tags(tagged).split() == story.split()
    assert tags.auto_tag(tagged) == tagged


def test_keywords_match_whole_words():
    assert tags.guess_tag("She walked toward the warehouse.") == "neutral"


def test_sentence_splitting_loses_no_words():
    text = ("I am Mr. Quill, and this is my ledger. One chance. " + "word " * 120
            + 'He said "Run now." Then he left the room.')
    pieces = split_sentences(text, 100)
    assert " ".join(pieces).split() == text.split()
    assert max(map(len, pieces)) <= 100
    assert not any(p.endswith("Mr.") for p in pieces)


def test_unbroken_text_is_still_split():
    pieces = split_sentences("a" * 950, 300)
    assert "".join(pieces) == "a" * 950 and max(map(len, pieces)) <= 300


def test_alignment_interpolates_missed_words_inside_chunk():
    chunk = {"text": "one big red dog", "tag": "calm", "unit": 0, "start": 10.0, "end": 12.0}
    heard = [{"text": "1", "start": 10.1, "end": 10.4}, {"text": "dog.", "start": 11.5, "end": 11.9}]
    words, coverage = timestamps.time_words([chunk], heard)
    assert coverage == 0.5
    assert words[0]["start"] == 10.1 and words[-1]["end"] == 11.9
    assert all(10 <= w["start"] <= w["end"] <= 12 for w in words)
    assert [w["start"] for w in words] == sorted(w["start"] for w in words)


def test_cues_do_not_overlap_and_srt_time():
    words = [{"text": f"w{i}.", "start": i * 0.5, "end": i * 0.5 + 0.4, "unit": i // 3}
             for i in range(30)]
    cues = timestamps.build_cues(words, audio_end=15.0)
    assert all(a["end"] <= b["start"] for a, b in zip(cues, cues[1:]))
    assert timestamps.srt_time(3661.5) == "01:01:01,500"


def test_max_words_limits_every_cue():
    words = [{"text": f"w{i}" + ("." if i % 12 == 11 else ""), "start": i * 0.4,
              "end": i * 0.4 + 0.3, "unit": 0} for i in range(40)]
    for limit in (3, 5, 8):
        cues = timestamps.build_cues(words, audio_end=17.0, max_words=limit)
        counts = [len(c["text"].split()) for c in cues]
        assert max(counts) <= limit
        assert " ".join(c["text"] for c in cues).split() == [w["text"] for w in words]
        assert all(a["end"] <= b["start"] for a, b in zip(cues, cues[1:]))
    assert max(len(c["text"].split()) for c in timestamps.build_cues(words, audio_end=17.0)) > 8
