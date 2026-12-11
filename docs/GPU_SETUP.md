# GPU setup (example: RTX 3070 Ti, 8 GB)

**Windows: just run `powershell -ExecutionPolicy Bypass -File .\freetext2speech.ps1`.** It does all of the
steps below for you. This page is the manual version, for Linux or if you want to see each step.

## 1. Install

You need a current NVIDIA driver and Python 3.12. You do **not** need to install the CUDA Toolkit
for PyTorch: the CUDA build of PyTorch brings its own libraries.

**Windows (PowerShell)**, inside the `freetext2speech` folder:

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[qwen,web]"
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

**Linux:** use `python3.12 -m venv .venv-gpu && source .venv-gpu/bin/activate`, then the same
three `pip` commands.

Install PyTorch **first**. A plain `pip install` on Windows gives a CPU-only PyTorch.
Use a new environment, because `qwen-tts` pins some library versions.

## 2. Check the GPU

```text
freetext2speech gpu
```

You want `Usable GPU : yes`, your card's name, and `Will use : Qwen3-TTS on GPU`.
If it says CPU-only build, run:

```text
pip install --force-reinstall torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

## 3. Test

Record or choose a 5-15 s MP3 of a voice you may clone, then:

```text
freetext2speech generate examples/story.txt -v myvoice.mp3 -o outputs/test.mp3 --auto-tag --device cuda --i-have-permission
```

`--device cuda` stops with an explanation if the GPU cannot be used by the voice model,
instead of silently using the CPU. The first run downloads the models (several GB).

The end of the output shows the model, the GPU and the time taken. To compare with the CPU engine
(needs `pip install -e ".[pocket]"` and the Hugging Face step in the README):

```text
freetext2speech generate examples/story.txt -v myvoice.mp3 -o outputs/cpu.mp3 --device cpu --i-have-permission
```

Run each twice and compare the second runs, so downloads are not counted. These are two different
models, so listen to the quality as well as reading the time.

Web page: `freetext2speech web --device cuda`, then open <http://127.0.0.1:8000>.
You can watch GPU memory with `nvidia-smi` in a second terminal.

## How the choice works

| Option | `auto` (default) | `cuda` | `cpu` |
|---|---|---|---|
| `--device` | GPU if usable, else CPU | GPU or an error | CPU only |
| `--engine auto` | Qwen if a GPU has 3.5 GB or more and `qwen-tts` is installed, else Pocket TTS | | Pocket TTS |
| `--qwen-model` | 1.7B on cards with 7 GB or more, else 0.6B | | |
| `--whisper-device` | Same GPU as the voice model, else CPU | GPU, retried on CPU if it fails | CPU |

With several GPUs, the one with the most free memory is used.

## Voice transcript

Qwen clones better when it knows the words spoken in your sample. If you give no `--ref-text`,
Whisper writes them down and the app shows them as a warning. If they are wrong, run again with
`--ref-text "the exact words"` (or the transcript box on the web page).

## Problems

| Message or symptom | What to try |
|---|---|
| Out of memory | Close games, browsers with many tabs and other AI apps. Then use `--qwen-model 0.6b`. |
| Very slow although the GPU is used | Check `nvidia-smi`. If memory is full, Windows may be using system RAM. Use `--qwen-model 0.6b`. |
| `SoX could not be found` | Printed by a dependency of `qwen-tts`. It is optional and safe to ignore. |
| `flash-attn` is not installed | Not needed. This app uses PyTorch's built-in SDPA attention. |
| Whisper ran on CPU | The audio and timestamps are still created. The warning shows the reason, often a missing CUDA 12 cuBLAS or cuDNN 9 library. See the [faster-whisper GPU notes](https://github.com/SYSTRAN/faster-whisper#gpu). |
