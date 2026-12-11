# Changelog

## 0.3.0

- New `evaluate` command: transcribes the generated audio and reports the word error rate against
  the script (`--max-wer` makes it usable in scripts and CI)
- Code style checked with ruff in CI; contributing guide and issue templates
- Renamed to FreeText2Speech (`freetext2speech`, short alias `ft2s`)

## 0.2.0

- Subtitle length: any number of words (1-100) or auto, default 8, in the CLI and the web page
- `transcribe` command and "MP3 to subtitles" tab: subtitles from any audio file
- Download progress with percent, speed and time left; GPU is detected and used automatically
- One-command Windows installer

## 0.1.0

- First version: text + voice sample to MP3 with SRT and word timestamps; CLI and web page;
  Qwen3-TTS on NVIDIA GPUs, Pocket TTS on CPU
