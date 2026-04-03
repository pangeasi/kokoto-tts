from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kokoro_spanish import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TEXT,
    DEFAULT_VOICE,
    KokoroSpanishError,
    KokoroSpanishService,
    pcm16_wav_bytes,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
service = KokoroSpanishService()
export_jobs_lock = Lock()


@dataclass
class ExportJob:
    status: str
    progress: int
    detail: str
    wav_bytes: bytes | None = None
    error: str | None = None


export_jobs: dict[str, ExportJob] = {}


class StreamRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = Field(default=DEFAULT_VOICE)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


app = FastAPI(title="Kokoro TTS Spanish Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/voices")
def voices() -> dict[str, object]:
    try:
        available = service.list_spanish_voices()
    except KokoroSpanishError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "voices": available,
        "defaultVoice": DEFAULT_VOICE,
        "defaultText": DEFAULT_TEXT,
        "sampleRate": DEFAULT_SAMPLE_RATE,
    }


@app.post("/api/stream")
async def stream_audio(payload: StreamRequest) -> StreamingResponse:
    try:
        stream = service.stream_synthesis(
            text=payload.text,
            voice=payload.voice,
            speed=payload.speed,
        )
    except KokoroSpanishError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(
        stream,
        media_type=f"application/octet-stream; rate={DEFAULT_SAMPLE_RATE}",
        headers={"X-Audio-Sample-Rate": str(DEFAULT_SAMPLE_RATE)},
    )


@app.post("/api/export")
def export_audio(payload: StreamRequest) -> StreamingResponse:
    try:
        result = service.synthesize(
            text=payload.text,
            voice=payload.voice,
            speed=payload.speed,
        )
    except KokoroSpanishError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wav_bytes = pcm16_wav_bytes(result.audio, result.sample_rate)
    return StreamingResponse(
        iter([wav_bytes]),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="kokoro-export.wav"'},
    )


def run_export_job(job_id: str, payload: StreamRequest) -> None:
    def update_progress(progress: int, detail: str) -> None:
        with export_jobs_lock:
            job = export_jobs[job_id]
            job.status = "processing"
            job.progress = progress
            job.detail = detail

    try:
        result = service.synthesize(
            text=payload.text,
            voice=payload.voice,
            speed=payload.speed,
            progress_callback=update_progress,
        )
        with export_jobs_lock:
            job = export_jobs[job_id]
            job.status = "processing"
            job.progress = 98
            job.detail = "Empaquetando el archivo WAV..."
        wav_bytes = pcm16_wav_bytes(result.audio, result.sample_rate)
    except KokoroSpanishError as exc:
        with export_jobs_lock:
            job = export_jobs[job_id]
            job.status = "error"
            job.error = str(exc)
            job.detail = str(exc)
        return

    with export_jobs_lock:
        job = export_jobs[job_id]
        job.status = "completed"
        job.progress = 100
        job.detail = "El archivo WAV esta listo para descargar."
        job.wav_bytes = wav_bytes


@app.post("/api/export/jobs")
def create_export_job(payload: StreamRequest) -> dict[str, str]:
    job_id = uuid4().hex
    with export_jobs_lock:
        export_jobs[job_id] = ExportJob(
            status="queued",
            progress=0,
            detail="Preparando la exportacion...",
        )
    Thread(target=run_export_job, args=(job_id, payload), daemon=True).start()
    return {"jobId": job_id}


@app.get("/api/export/jobs/{job_id}")
def get_export_job(job_id: str) -> dict[str, object]:
    with export_jobs_lock:
        job = export_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="La exportacion no existe.")
        return {
            "status": job.status,
            "progress": job.progress,
            "detail": job.detail,
            "error": job.error,
        }


@app.get("/api/export/jobs/{job_id}/download")
def download_export_job(job_id: str) -> StreamingResponse:
    with export_jobs_lock:
        job = export_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="La exportacion no existe.")
        if job.status != "completed" or job.wav_bytes is None:
            raise HTTPException(status_code=409, detail="La exportacion aun no ha terminado.")
        wav_bytes = job.wav_bytes
        del export_jobs[job_id]

    return StreamingResponse(
        iter([wav_bytes]),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="kokoro-export.wav"'},
    )
