"""Web page + small JSON API (FastAPI). Meant to run on your own computer."""
from __future__ import annotations

import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import device as devices
from .engines import ENGINES, choose_engine, create_engine
from .pipeline import Options, narrate
from .subtitles import subtitles_from_audio
from .tags import STYLES, auto_tag
from .timestamps import MAX_WORDS_LIMIT, srt_from_json

STATIC = Path(__file__).parent / "static"
MAX_VOICE_BYTES = 15 * 1024 * 1024
MAX_AUDIO_BYTES = 200 * 1024 * 1024       # audio to transcribe (about 3 hours of MP3)
WHISPER_MODELS = ("tiny", "base", "small", "medium")
VOICE_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
MAX_PENDING = 3
KEEP_JOBS = 20


class TagRequest(BaseModel):
    text: str
    method: str = "rules"


def create_app(default_engine: str = "auto", work_dir: str | Path = "outputs/web",
               device: str = "auto", qwen_model: str = "auto") -> FastAPI:
    # detected once at start-up, before any model takes GPU memory
    info = devices.detect() if device != "cpu" else devices.DeviceInfo()
    if default_engine == "auto":
        default_engine = choose_engine("english", device, info)
    app = FastAPI(title="freetext2speech")
    work = Path(work_dir).resolve()
    jobs: dict[str, dict] = {}
    engines: dict[tuple, object] = {}
    lock = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1)      # one narration at a time on a CPU

    # Local use only: reject other Host names (blocks DNS rebinding).
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        """Stop other websites from sending jobs to this local server."""
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and \
                origin.split("://")[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def config():
        return {"default_engine": default_engine, 
                "gpu": info.name if info.cuda else "", "gpu_gb": round(info.total_gb, 1),
                "gpu_problem": info.problem,
                "tags": list(STYLES),
                "engines": [{"name": e.name, "label": e.label, "installed": e.installed(),
                             "needs_gpu": e.needs_gpu, "supports_emotion": e.supports_emotion,
                             "languages": list(e.languages)}
                            for e in ENGINES.values()
                            if e.name != "demo" or default_engine == "demo"]}

    @app.post("/api/tag")
    def tag(req: TagRequest):
        try:
            return {"text": auto_tag(req.text, req.method)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(502, "Ollama is not reachable on localhost:11434.") from exc

    def run(job_id: str, text: str, voice: Path, engine_name: str, language: str, ref_text: str):
        job = jobs[job_id]
        job["status"] = "running"
        try:
            key = (engine_name, language)
            if key not in engines:
                engines.clear()                      # keep one model in memory
                devices.free_memory()
                engines[key] = create_engine(engine_name, language, device=device,
                                             qwen_model=qwen_model)
            result = narrate(text, voice, engines[key], work / job_id, "narration",
                             Options(ref_text=ref_text),
                             progress=lambda f, m: job.update(progress=f, message=m))
            job.update(engine=result.engine, device=result.device, gpu=result.gpu_name,
                       seconds=result.seconds)
            job.update(status="done", duration=result.duration, timing=result.timing,
                       sentences=result.sentences, warnings=result.warnings,
                       files={k: getattr(result, k) for k in ("mp3", "srt", "csv", "json", "tagged")})
        except Exception as exc:
            job.update(status="error", message=str(exc))
            engines.clear()                          # a failed model is reloaded next time
            devices.free_memory()
        finally:
            voice.unlink(missing_ok=True)            # the uploaded voice is not kept

    @app.post("/api/jobs")
    def create_job(voice: UploadFile = File(...), text: str = Form(...),
                   engine: str = Form(default_engine), language: str = Form("english"),
                   ref_text: str = Form(""), consent: bool = Form(False)):
        if not consent:
            raise HTTPException(400, "Confirm that you may use this voice.")
        if not text.strip():
            raise HTTPException(400, "Enter the text to read.")
        if engine not in ENGINES:
            raise HTTPException(400, "Unknown engine.")
        if language not in ENGINES[engine].languages:
            raise HTTPException(400, "This engine does not support that language.")
        suffix = Path(voice.filename or "").suffix.lower()
        if suffix not in VOICE_EXTENSIONS:
            raise HTTPException(400, "Upload an MP3 voice sample (WAV, M4A, OGG, FLAC also work).")
        data = voice.file.read(MAX_VOICE_BYTES + 1)
        if not data or len(data) > MAX_VOICE_BYTES:
            raise HTTPException(400, "The voice sample must be under 15 MB.")
        with lock:
            if sum(j["status"] in ("queued", "running") for j in jobs.values()) >= MAX_PENDING:
                raise HTTPException(429, "Too many narrations are waiting. Try again later.")
            finished = [k for k, j in jobs.items() if j["status"] in ("done", "error")]
            for old in finished[:max(0, len(jobs) - KEEP_JOBS + 1)]:
                jobs.pop(old)
                shutil.rmtree(work / old, ignore_errors=True)
            job_id = uuid.uuid4().hex
            jobs[job_id] = {"status": "queued", "progress": 0.0, "message": "Waiting",
                            "kind": "narrate"}
        folder = work / job_id
        folder.mkdir(parents=True)
        path = folder / f"voice{suffix}"             # never use the uploaded file name
        path.write_bytes(data)
        worker.submit(run, job_id, text, path, engine, language, ref_text)
        return {"id": job_id}

    def run_transcribe(job_id: str, audio_path: Path, language: str, model: str):
        job = jobs[job_id]
        job["status"] = "running"
        try:
            result = subtitles_from_audio(
                audio_path, work / job_id, "subtitles", language, model, device,
                progress=lambda f, m: job.update(progress=f, message=m))
            job.update(status="done", kind="transcribe", duration=result.duration,
                       device=result.device, seconds=result.seconds,
                       sentences=result.sentences, warnings=result.warnings,
                       files={k: getattr(result, k) for k in ("srt", "csv", "json")})
        except Exception as exc:
            job.update(status="error", message=str(exc))
        finally:
            audio_path.unlink(missing_ok=True)

    @app.post("/api/transcribe")
    def create_transcribe_job(audio: UploadFile = File(...), language: str = Form("auto"),
                              model: str = Form("small")):
        if model not in WHISPER_MODELS:
            raise HTTPException(400, "Unknown Whisper model.")
        if language.lower() != "auto" and not language.isascii():
            raise HTTPException(400, "Unknown language.")
        suffix = Path(audio.filename or "").suffix.lower()
        if suffix not in VOICE_EXTENSIONS:
            raise HTTPException(400, "Upload an MP3 (WAV, M4A, OGG, FLAC also work).")
        folder_data = audio.file.read(MAX_AUDIO_BYTES + 1)
        if not folder_data or len(folder_data) > MAX_AUDIO_BYTES:
            raise HTTPException(400, "The audio file must be under 200 MB.")
        with lock:
            if sum(j["status"] in ("queued", "running") for j in jobs.values()) >= MAX_PENDING:
                raise HTTPException(429, "Too many jobs are waiting. Try again later.")
            finished = [k for k, j in jobs.items() if j["status"] in ("done", "error")]
            for old in finished[:max(0, len(jobs) - KEEP_JOBS + 1)]:
                jobs.pop(old)
                shutil.rmtree(work / old, ignore_errors=True)
            job_id = uuid.uuid4().hex
            jobs[job_id] = {"status": "queued", "progress": 0.0, "message": "Waiting",
                            "kind": "transcribe"}
        folder = work / job_id
        folder.mkdir(parents=True)
        path = folder / f"audio{suffix}"
        path.write_bytes(folder_data)
        worker.submit(run_transcribe, job_id, path, language.lower(), model)
        return {"id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404, "Unknown job.")
        return {k: v for k, v in jobs[job_id].items() if k != "files"}

    @app.get("/api/jobs/{job_id}/{kind}")
    def download(job_id: str, kind: str,
                 max_words: int | None = Query(None, ge=0, le=MAX_WORDS_LIMIT)):
        files = jobs.get(job_id, {}).get("files", {})
        path = files.get(kind)
        if not path or not path.is_file():
            raise HTTPException(404, "File not found.")
        if kind == "srt" and max_words is not None:   # same timings, other subtitle length
            body = srt_from_json(files["json"], max_words)
            label = f"{max_words}w" if max_words else "auto"
            return Response(body, media_type="text/plain; charset=utf-8", headers={
                "Content-Disposition": f'attachment; filename="{path.stem}_{label}.srt"'})
        media = {"mp3": "audio/mpeg", "json": "application/json"}.get(kind, "text/plain")
        return FileResponse(path, media_type=media, filename=path.name)

    return app
