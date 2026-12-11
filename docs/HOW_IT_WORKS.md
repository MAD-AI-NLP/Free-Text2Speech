# How it works

1. **Voice sample**: decoded with ffmpeg to 24 kHz mono, silence trimmed, at most 30 s kept.
2. **Tags**: `[tag]` markers are removed from the spoken text. A tag stays active until the next one.
3. **Chunks**: paragraphs are split into sentences. Very short sentences are merged, very long ones split.
4. **Synthesis**: one chunk at a time, with retries if a chunk is suspiciously long.
5. **Clean-up**: long silences are shortened; the tag's pace, loudness and pause are applied.
6. **Export**: chunks are joined and saved as a 192 kbps MP3.
7. **Timestamps**: each chunk's start and end are known from the audio itself. With faster-whisper,
   word times are measured and aligned to *your* text inside each chunk. Without it, they are
   estimated from word length.

## MP3 to subtitles

`freetext2speech transcribe` skips the voice model. The audio is decoded with ffmpeg and sent to
faster-whisper (in its own process, GPU first and CPU if that fails). Whisper's words and times
are cut into cues with the same rules as above, so the words-per-subtitle option works the same.

## Quality check

`freetext2speech evaluate story.txt story.mp3` transcribes the audio with Whisper and compares the
words with your script (tags removed, case, punctuation and "7" / "seven" ignored). It reports the
word error rate and lists the words that differ. It measures how clearly the voice speaks the
script, as heard by Whisper; it does not measure how much the voice sounds like the sample.
Use `--max-wer 10` to fail a script or a CI job when the narration is worse than 10 %.

## Auto-tag

The offline method counts English keywords in each paragraph. It is predictable but simple, so
review the result. For other languages or better judgement, install [Ollama](https://ollama.com),
run `ollama pull qwen2.5:3b`, and choose the Ollama method. It only picks a label; it never
rewrites your story.
