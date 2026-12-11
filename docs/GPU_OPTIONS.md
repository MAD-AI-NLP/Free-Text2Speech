# Do I need a GPU?

**No.** Pocket TTS is designed for CPUs. With an NVIDIA GPU, see [GPU setup](GPU_SETUP.md).

| Option | GPU | Cost | Tags change the voice emotion? | Notes |
|---|---|---|---|---|
| **A. Pocket TTS** (default without a GPU) | No | Free, local | No (pace, pauses, loudness only) | Small and fast. The authors report about 6x faster than real time on a MacBook Air M4, and about 2.3-2.5x on a 4-vCPU cloud VM. |
| **B. Chatterbox** | Optional | Free, local | Partly (expressiveness strength, not named emotions) | English here. Much heavier, so expect it to be slow on CPU (not measured for this repo). Upstream says the project is retired (August 2026). Output is watermarked. |
| **C. Qwen3-TTS Base** (default with a GPU) | NVIDIA | Free on Kaggle/Colab within their limits, or your own card | No (the Base model takes no style instructions) | A 6-8 GB card is enough. Uses a transcript of the voice sample (written by Whisper if you give none). |
| **D. Rented cloud GPU** | Rented | Paid per hour | Same as the engine you run | Run option C there. Check current prices with the provider. |
| **E. Hosted TTS API** (e.g. ElevenLabs) | No | Paid, free tiers are limited | Yes, on models that support audio tags | Closest to the screenshot. Your text and voice sample leave your computer. Not implemented in this repo. |

## How to choose

- Long narrations on a normal laptop: **A**.
- You want more dramatic delivery and can wait: try **B** on a short paragraph first.
- You want the best voice quality: **C**.
- Real `[intense]` / `[urgent]` acting is a must: **E**, and expect to pay for regular use.

## Running option B

Chatterbox pins its own library versions, so give it a separate Python 3.11 environment:

```bash
python3.11 -m venv .venv-chatterbox && source .venv-chatterbox/bin/activate
pip install chatterbox-tts
pip install -e ".[web]"
freetext2speech web --engine chatterbox
```

Add `pip install faster-whisper` for measured word timings.

## Running option C

See [GPU setup](GPU_SETUP.md).
