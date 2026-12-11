# Contributing

Thanks for helping. Bug reports, new engines and better docs are all welcome.

## Set up

```bash
git clone https://github.com/MAD-AI-NLP/FreeText2Speech.git
cd FreeText2Speech
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[web,dev]"
pytest -q
ruff check .
```

The tests download no models: they use the `demo` engine and a stand-in for Whisper, and the GPU
logic is tested with simulated hardware. Please keep it that way. A change that needs a real model
should be testable with a fake one.

## Code map

| File | Job |
|---|---|
| `cli.py`, `web.py`, `static/index.html` | Command line, web API, web page |
| `pipeline.py` | Text + voice -> MP3 + timestamps (`narrate`) |
| `subtitles.py` | Audio -> subtitles (`subtitles_from_audio`) |
| `timestamps.py` | Word alignment, subtitle cues, SRT / CSV / JSON |
| `metrics.py` | Word error rate (`evaluate`) |
| `engines.py` | Voice engines |
| `device.py`, `hub.py` | GPU detection, model download with progress |
| `tags.py` | Delivery tags and auto-tagging |

## Adding a voice engine

Subclass `Engine` in `engines.py` and add it to `ENGINES`. It needs:

- `load()`: download and load the model (use `hub.ensure(...)` so users see download progress), and
  set `self.device` with `self.pick_device()`
- `set_voice(wav, ref_text)`: prepare the cloned voice from a clean WAV
- `synthesize(text, style)`: return a mono float32 NumPy array at `self.sample_rate`
- the class attributes `name`, `label`, `module`, `install`, `needs_gpu`, `languages`, `max_chars`

Heavy libraries must be imported inside `load()`, never at the top of the file. Add a test with a
fake model, like the Qwen tests in `tests/test_gpu.py`.

## Pull requests

- One change per pull request, with a test when behaviour changes
- `pytest -q` and `ruff check .` must pass
- Keep `freetext2speech.ps1` ASCII-only (CI checks this) and compatible with Windows PowerShell 5.1
- Update `README.md` and `CHANGELOG.md` for anything a user can see

## Security

The web server is for local use. If you find a way to attack it (path traversal, cross-site
requests, unsafe uploads), please open a private security advisory on GitHub instead of a public issue.
