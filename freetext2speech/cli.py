"""Command line interface."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__, metrics
from . import device as devices
from .engines import ENGINES, choose_engine, create_engine
from .pipeline import Options, narrate
from .subtitles import subtitles_from_audio
from .tags import STYLES, auto_tag
from .timestamps import DEFAULT_MAX_WORDS, MAX_WORDS_LIMIT, parse_max_words, srt_from_json


def _read_story(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8-sig")


def _tag_options(p):
    p.add_argument("--tag-method", choices=["rules", "ollama"], default="rules")
    p.add_argument("--ollama-model", default="qwen2.5:3b")


def _cli_progress():
    """Print progress lines; download lines (which update twice a second) at most every 3 s."""
    last = {"time": 0.0}

    def show(fraction: float, message: str) -> None:
        if message.startswith("Downloading"):
            if time.time() - last["time"] < 3 and "(" in message and "%)" in message:
                return
            last["time"] = time.time()
        print(f"[{fraction:>4.0%}] {message}", file=sys.stderr, flush=True)
    return show


def _words_arg(value: str) -> int:
    try:
        return parse_max_words(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _add_max_words(p) -> None:
    p.add_argument("--max-words", type=_words_arg, default=DEFAULT_MAX_WORDS, metavar="N|auto",
                   help=f"most words per subtitle: any number 1-{MAX_WORDS_LIMIT}, or auto "
                        f"(default {DEFAULT_MAX_WORDS})")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="freetext2speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Free text-to-speech in a cloned voice, with subtitles: MP3 + SRT + word timestamps.",
        epilog="""examples:
  freetext2speech generate story.txt -v voice.mp3 --auto-tag --i-have-permission
  freetext2speech transcribe talk.mp3 --language french --max-words 5
  freetext2speech srt outputs/story_timestamps.json --max-words auto
  freetext2speech evaluate story.txt outputs/story.mp3
  freetext2speech web --open
  freetext2speech gpu

The short name ft2s works too. Help for one command: freetext2speech generate --help""")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create the narration")
    g.add_argument("story", help="text file, or - to read from standard input")
    g.add_argument("-v", "--voice", required=True, help="speaker sample (MP3, about 5-15 s)")
    g.add_argument("-o", "--output", default="outputs/story.mp3", help="output MP3 path")
    g.add_argument("--auto-tag", action="store_true", help="add delivery tags automatically")
    _tag_options(g)
    g.add_argument("--engine", choices=["auto", *ENGINES], default="auto",
                   help="auto: Qwen on a suitable NVIDIA GPU if installed, else Pocket TTS")
    g.add_argument("--device", choices=devices.CHOICES, default="auto",
                   help="auto: use the NVIDIA GPU if there is one; cuda: require it")
    g.add_argument("--qwen-model", choices=["auto", "1.7b", "0.6b"], default="auto")
    g.add_argument("--whisper-device", choices=devices.CHOICES, default="auto")
    g.add_argument("--language", default="english")
    g.add_argument("--timing", choices=["auto", "whisper", "estimate"], default="auto")
    g.add_argument("--whisper-model", default="small", help="tiny, base, small, medium, large-v3")
    g.add_argument("--ref-text", default="",
                   help="words spoken in the voice sample (qwen; transcribed if empty)")
    _add_max_words(g)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--i-have-permission", action="store_true",
                   help="confirm you may clone this voice (required)")

    t = sub.add_parser("tag", help="only add tags, so you can edit them before generating")
    t.add_argument("story")
    t.add_argument("-o", "--output", help="save to a file instead of printing")
    _tag_options(t)

    s = sub.add_parser("srt", help="rebuild the subtitles with another words-per-subtitle limit")
    s.add_argument("timestamps", help="the *_timestamps.json file made by generate")
    _add_max_words(s)
    s.add_argument("-o", "--output", help="SRT file to write (default: next to the JSON)")

    a = sub.add_parser("transcribe", help="make subtitles (SRT) from an MP3 or other audio file")
    a.add_argument("audio", help="MP3, WAV, M4A, OGG or FLAC file")
    a.add_argument("-o", "--output", help="SRT file to write (default: outputs/<name>.srt)")
    a.add_argument("--language", default="auto",
                   help='spoken language: auto (detect), english, french, arabic, ... or a code like "fr"')
    a.add_argument("--whisper-model", default="small", help="tiny, base, small, medium, large-v3")
    a.add_argument("--device", choices=devices.CHOICES, default="auto")
    _add_max_words(a)

    e = sub.add_parser("evaluate", help="quality check: word error rate of an audio file against its script")
    e.add_argument("story", help="the script (tags are ignored)")
    e.add_argument("audio", help="the generated MP3")
    e.add_argument("--language", default="english")
    e.add_argument("--whisper-model", default="small", help="tiny, base, small, medium, large-v3")
    e.add_argument("--device", choices=devices.CHOICES, default="auto")
    e.add_argument("--max-wer", type=float, metavar="PERCENT",
                   help="exit with an error if the word error rate is higher (for scripts and CI)")

    w = sub.add_parser("web", help="start the web page")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--engine", choices=["auto", *ENGINES], default="auto")
    w.add_argument("--device", choices=devices.CHOICES, default="auto")
    w.add_argument("--open", action="store_true", help="open the page in your browser")
    w.add_argument("--qwen-model", choices=["auto", "1.7b", "0.6b"], default="auto")

    sub.add_parser("gpu", help="check which GPU is available and what will be used")

    sub.add_parser("engines", help="list the engines and the tags")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "engines":
            for e in ENGINES.values():
                print(f"{e.name:<11} {'installed' if e.installed() else 'not installed':<14}"
                      f"{'GPU' if e.needs_gpu else 'CPU':<4} {e.label}")
            print("\nTags:", " ".join(f"[{t}]" for t in STYLES))
        elif args.command == "gpu":
            info = devices.detect()
            print(devices.report(info))
            name = choose_engine("english", "auto", info)
            print(f"\nWill use     : {ENGINES[name].label} on {'GPU' if info.cuda else 'CPU'}"
                  f"{'' if ENGINES[name].installed() else ' (not installed yet)'}")
            if info.cuda and not ENGINES["qwen"].installed():
                print('For the Qwen3-TTS voice model on this GPU: pip install -e ".[qwen,web]"')
        elif args.command == "srt":
            src = Path(args.timestamps)
            label = f"{args.max_words}w" if args.max_words else "auto"
            out = Path(args.output) if args.output else src.with_name(
                src.name.replace("_timestamps.json", "") + f"_{label}.srt")
            out.write_text(srt_from_json(src, args.max_words), encoding="utf-8")
            print(out)
        elif args.command == "transcribe":
            src = Path(args.audio)
            out = Path(args.output) if args.output else Path("outputs") / (src.stem + ".srt")
            result = subtitles_from_audio(
                src, out.parent, out.stem, args.language, args.whisper_model, args.device,
                args.max_words, progress=_cli_progress())
            for warning in result.warnings:
                print("warning:", warning, file=sys.stderr)
            print(f"\n{result.duration:.1f}s of audio in {result.seconds:.1f}s on {result.device}")
            for path in (result.srt, result.csv, result.json):
                print(" ", path)
        elif args.command == "evaluate":
            result = metrics.evaluate(_read_story(args.story), args.audio, args.language,
                                      args.whisper_model, args.device)
            print(metrics.summary(result))
            if args.max_wer is not None and result.wer * 100 > args.max_wer:
                print(f"error: word error rate {result.wer:.1%} is above {args.max_wer:g}%",
                      file=sys.stderr)
                return 3
        elif args.command == "tag":
            tagged = auto_tag(_read_story(args.story), args.tag_method, args.ollama_model)
            if args.output:
                Path(args.output).write_text(tagged + "\n", encoding="utf-8")
            else:
                print(tagged)
        elif args.command == "web":
            try:
                import uvicorn

                from .web import create_app
            except ImportError:
                print('The web page needs extra packages: pip install -e ".[web]"', file=sys.stderr)
                return 1
            if args.open:
                import threading
                import webbrowser
                threading.Timer(2.0, webbrowser.open, [f"http://{args.host}:{args.port}"]).start()
            devices.resolve(args.device)          # fail now if cuda is required but missing
            uvicorn.run(create_app(default_engine=args.engine, device=args.device,
                                   qwen_model=args.qwen_model),
                        host=args.host, port=args.port, access_log=False)
        else:
            if not args.i_have_permission:
                print("Only clone a voice you own or have permission to use.\n"
                      "Add --i-have-permission to confirm.", file=sys.stderr)
                return 2
            out = Path(args.output)
            result = narrate(
                _read_story(args.story), args.voice,
                create_engine(args.engine, args.language, args.seed, args.device,
                              args.qwen_model),
                out.parent, out.stem,
                Options(auto_tag=args.auto_tag, tag_method=args.tag_method,
                        ollama_model=args.ollama_model, timing=args.timing,
                        whisper_model=args.whisper_model, whisper_device=args.whisper_device,
                        max_words=args.max_words,
                        ref_text=args.ref_text),
                progress=_cli_progress())
            for warning in result.warnings:
                print("warning:", warning, file=sys.stderr)
            where = (f"GPU ({result.gpu_name})" if result.device.startswith("cuda") else "CPU")
            print(f"\n{result.engine} on {where}")
            print(f"{result.duration:.1f}s of audio in {result.seconds:.1f}s, "
                  f"word timing: {result.timing}")
            for path in (result.mp3, result.srt, result.csv, result.json, result.tagged):
                print(" ", path)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
