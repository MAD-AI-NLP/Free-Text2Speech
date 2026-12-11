# FreeText2Speech

[![tests](https://github.com/MAD-AI-NLP/Free-Text2Speech/actions/workflows/tests.yml/badge.svg)](https://github.com/MAD-AI-NLP/Free-Text2Speech/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10--3.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Free, local text-to-speech in a voice you provide, with subtitles.**
Give it a 5-second voice sample and a story. You get an MP3 narration, an SRT subtitle file and
word-level timestamps. It runs on your own machine, **uses your NVIDIA GPU when there is one and
falls back to the CPU when there is not**. Nothing is sent to a cloud service.

It is a command line tool first (`freetext2speech`, or `ft2s` for short). A web page is included
for people who prefer a UI.

![FreeText2Speech web page](docs/screenshot.png)

*The web page, shown with the demo engine. Everything it does is also available from the command line.*

```console
$ freetext2speech generate story.txt -v my_voice.mp3 --auto-tag --i-have-permission
[ 2%] Downloading Qwen3-TTS 1.7B: 1.2 GB of 4.5 GB (27%), 38 MB/s, about 1m 25s left
[28%] Qwen3-TTS (voice cloning) is running on GPU: NVIDIA GeForce RTX 3070 Ti
[32%] Narrating sentence 1 of 42
...
[100%] Done
  outputs/story.mp3   outputs/story.srt   outputs/story_timestamps.json   outputs/story_sentences.csv
```

*(Illustrative output; speeds depend on your hardware.)*

## What it does

| You have | Command | You get |
|---|---|---|
| A story (text) and a voice sample | `generate` | MP3 narration + SRT + CSV + JSON timestamps |
| An MP3 / recording | `transcribe` | SRT + CSV + JSON timestamps |
| A previous result | `srt` | A new SRT with different subtitle length, no re-generation |
| A story you want to direct | `tag` | The story with delivery tags (`[intense]`, `[calm]`...) to edit |
| A narration to check | `evaluate` | Word error rate against the script, and the words that differ |

- **Voice cloning** from a short sample (MP3, WAV, M4A, OGG, FLAC)
- **Auto-tag**: adds pace, pause and loudness tags per paragraph (offline rules, or a local Ollama model)
- **Subtitles you control**: any number of words per subtitle (1-100) or `auto`; default 8
- **Exact timestamps**: your own text is what appears in the subtitles; Whisper only supplies the timing
- **GPU aware**: detects the card, picks the model that fits its memory, and retries on CPU if the GPU fails
- **No length limit** on the text
- **Private**: runs locally; the web server only listens on `127.0.0.1`

## Install

### Windows (one command, PowerShell)

Needs Windows 10/11 and about 15 GB of free disk space.

```powershell
git clone https://github.com/MAD-AI-NLP/Free-Text2Speech.git
cd Free-Text2Speech
powershell -ExecutionPolicy Bypass -File .\freetext2speech.ps1
```

The script finds (or installs) Python 3.12, creates `.venv`, detects your NVIDIA GPU, installs the
matching PyTorch, checks it, and opens the web page. The first run takes 10-20 minutes; later runs
start in seconds. It also runs the CLI, so you never need to activate anything:

```powershell
.\freetext2speech.ps1 generate examples\story.txt -v my_voice.mp3 --i-have-permission
.\freetext2speech.ps1 gpu
```

Script options (put them first): `--cpu`, `--reinstall`, `--setup-only`.

### Linux / macOS (manual)

Needs Python 3.10 - 3.13.

```bash
git clone https://github.com/MAD-AI-NLP/Free-Text2Speech.git
cd Free-Text2Speech
python -m venv .venv && source .venv/bin/activate
pip install -e ".[pocket,web]"           # CPU
# NVIDIA GPU: see docs/GPU_SETUP.md, then:  pip install -e ".[qwen,web]"
```

CPU voice cloning with Pocket TTS needs a one-time free Hugging Face login: accept the terms at
<https://huggingface.co/kyutai/pocket-tts>, then run `hf auth login`.

Check what will be used: `freetext2speech gpu`.

## Command line

### `generate`: story to MP3 + timestamps

```bash
freetext2speech generate story.txt -v my_voice.mp3 --i-have-permission
freetext2speech generate story.txt -v my_voice.mp3 --auto-tag --max-words 5 -o outputs/ep1.mp3 --i-have-permission
cat story.txt | freetext2speech generate - -v my_voice.mp3 --i-have-permission     # from stdin
```

| Option | Meaning |
|---|---|
| `-v, --voice` | Voice sample to clone (required) |
| `-o, --output` | Output MP3 path (default `outputs/story.mp3`) |
| `--auto-tag` | Add delivery tags automatically (`--tag-method rules\|ollama`) |
| `--engine` | `auto` (default), `qwen`, `pocket`, `chatterbox`, `demo` |
| `--device` | `auto` (use the GPU if present), `cuda` (require it), `cpu` |
| `--qwen-model` | `auto`, `1.7b`, `0.6b` (auto picks by GPU memory) |
| `--max-words` | Words per subtitle: `1`-`100` or `auto` (default `8`) |
| `--language` | `english` (default), `french`, ... (depends on the engine) |
| `--timing` | `auto` (Whisper if installed), `whisper`, `estimate` |
| `--whisper-model` | `tiny`, `base`, `small` (default), `medium`, `large-v3` |
| `--ref-text` | The words spoken in the sample (Qwen); transcribed for you if empty |
| `--seed` | Reproducible output |
| `--i-have-permission` | Required: you confirm you may clone this voice |

### `transcribe`: MP3 to subtitles

```bash
freetext2speech transcribe talk.mp3
freetext2speech transcribe talk.mp3 --language french --max-words 5 -o outputs/talk.srt
freetext2speech transcribe talk.mp3 --whisper-model medium      # slower, more accurate
```

### `srt`: change the subtitle length later

```bash
freetext2speech srt outputs/story_timestamps.json --max-words 3      # outputs/story_3w.srt
freetext2speech srt outputs/story_timestamps.json --max-words auto   # outputs/story_auto.srt
```

With a number the limit is exact: `12` means up to 12 words, wrapped over two lines. `auto` follows
sentences and pauses.

### `evaluate`: is the narration correct?

```bash
freetext2speech evaluate story.txt outputs/story.mp3
freetext2speech evaluate story.txt outputs/story.mp3 --max-wer 10    # exit code 3 if worse than 10 %
```

```text
Word error rate: 4.2%  (96 script words: 2 wrong, 1 missing, 1 extra)
  script fortifications      heard fortification
  script -                   heard the
```

Whisper transcribes the audio and it is compared with your script, ignoring tags, case and
punctuation. Use it to compare engines, models and seeds with a number instead of by ear.
*(Example output; your numbers will differ.)*

### Other commands

```bash
freetext2speech tag story.txt -o tagged.txt     # add tags, edit the file, then generate from it
freetext2speech engines                         # engines installed and available tags
freetext2speech gpu                             # GPU diagnosis and what will be used
freetext2speech web --open                      # start the web page
```

### Outputs

| File | Content |
|---|---|
| `story.mp3` | The narration (192 kbps) |
| `story.srt` | Subtitles |
| `story_sentences.csv` | Start, end and duration of each sentence |
| `story_timestamps.json` | Sentence and word times |
| `story_tagged.txt` | The tagged text that was used |

```srt
1
00:00:00,000 --> 00:00:02,700
Wireless telecommunications transformed
international correspondence dramatically

2
00:00:02,800 --> 00:00:03,900
the nineteen twenties.
```

## Tags

`neutral` `intense` `serious` `urgent` `calm` `sad` `mysterious` `excited` `dramatic` `hopeful`

```text
[intense]
One chance. Their own army had become their greatest danger.

[serious]
Deep inside France's Argonne Forest, an American unit was trapped.
```

A tag stays active until the next one and is never read aloud. With Pocket TTS and Qwen, tags change
**pace, pauses and loudness**. They do not change the emotion in the voice; Chatterbox does support
that. Edit the presets in [`freetext2speech/tags.py`](freetext2speech/tags.py).

## Engines

| Engine | Runs on | Notes |
|---|---|---|
| **Qwen3-TTS** (1.7B / 0.6B) | NVIDIA GPU, 3.5 GB+ | Highest quality; default when a GPU and the `qwen` extra are present |
| **Pocket TTS** | CPU | Default without a GPU; gated weights need a free Hugging Face login |
| Chatterbox | GPU or CPU | Separate Python 3.11 environment; upstream is no longer maintained |
| demo | CPU | Beeps, no speech. Tests the installation |

Details and trade-offs: [GPU and engine options](docs/GPU_OPTIONS.md), [GPU setup](docs/GPU_SETUP.md).

## Web page

```bash
freetext2speech web --open        # http://127.0.0.1:8000
```

Upload the voice, paste the text, click **Auto-tag** if you want, then **Generate speech**. The
**MP3 to subtitles** tab does the same as `transcribe`. The subtitle length control (number, chips
or Auto) updates the SRT download live.

![MP3 to subtitles](docs/screenshot_subtitles.png)

*Screenshot with stand-in data.*

## How it works

```
text ──> tags ──> sentences ──> TTS engine (cloned voice) ──> clean-up ──> MP3
                      │                                          │
                      └──── exact chunk boundaries ──────────────┤
                                                                 v
                              Whisper (word times) ──> align to YOUR text ──> SRT / CSV / JSON
```

Each sentence is synthesized separately, so its start and end are known exactly. Whisper then times
the words **inside each sentence only**, so an error can never drift past the sentence where it
happens. More: [how it works](docs/HOW_IT_WORKS.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `gpu` says the GPU is not usable, mentions a DLL | Install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), then `.\freetext2speech.ps1 --reinstall` |
| `The paging file is too small` (error 1455) | Close big apps, increase the Windows paging file, or use `--qwen-model 0.6b` |
| First run seems stuck | It is downloading models (several GB); the progress line shows percent and time left |
| `flash-attn` / `SoX` warnings | Harmless; the app does not need them |
| Out of GPU memory | Use `--qwen-model 0.6b`, or `--device cpu` |

Never use a global Python 3.14 for this project: PyTorch has no matching build.

## Privacy and security

The web server is for local use: it listens on `127.0.0.1`, rejects other host names and
cross-site requests, and has no accounts. Do not expose it to a network without adding
authentication. Uploaded audio is deleted after each job.

## Responsible use

Clone only your own voice, or a voice whose owner gave you clear permission. Do not impersonate
people or present generated audio as a real recording, and disclose synthetic voices where laws or
platform rules require it. Each model has its own licence and terms
([Pocket TTS](https://github.com/kyutai-labs/pocket-tts#prohibited-use),
[Chatterbox](https://github.com/resemble-ai/chatterbox),
[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)). Check them before publishing audio.

## Development

```bash
pip install -e ".[web,dev]" ruff
pytest -q
ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the code map and how to add a voice engine; changes are in the [CHANGELOG](CHANGELOG.md).

Tests use the demo engine and a stand-in for Whisper, so they download no models, and the GPU logic
is tested with simulated hardware. CI runs lint and the tests on Python 3.10 and 3.12, and checks that the
Windows installer stays valid PowerShell.

## Licence

MIT for this code. Model weights are **not** included and keep their own licences.
