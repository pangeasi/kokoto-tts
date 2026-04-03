from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable
import re
import wave

import numpy as np
from kokoro_onnx import Kokoro
from misaki.espeak import EspeakG2P

DEFAULT_TEXT = (
    "El perro de San Roque no tiene rabo, porque Ramón Ramírez se lo ha cortado"
)
DEFAULT_OUTPUT = Path("output.wav")
DEFAULT_MODEL = Path("models/kokoro-v1.0.onnx")
DEFAULT_VOICES = Path("models/voices-v1.0.bin")
DEFAULT_VOICE = "em_santa"
DEFAULT_SAMPLE_RATE = 24000
PARAGRAPH_PAUSE_MS = 180
SPANISH_VOICES = {
    "dora": "ef_dora",
    "alex": "em_alex",
    "santa": "em_santa",
}
MODEL_URL = (
    "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/"
    "kokoro-v1.0.onnx"
)
VOICES_URL = (
    "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/"
    "voices-v1.0.bin"
)


class KokoroSpanishError(RuntimeError):
    pass


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    phonemes: str
    voice: str


ProgressCallback = Callable[[int, str], None]


class KokoroSpanishService:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        voices_path: Path = DEFAULT_VOICES,
    ) -> None:
        self.model_path = model_path
        self.voices_path = voices_path
        self._kokoro: Kokoro | None = None
        self._g2p: EspeakG2P | None = None

    def ensure_assets(self) -> None:
        missing: list[str] = []
        if not self.model_path.exists():
            missing.append(
                f"Falta el modelo en '{self.model_path}'. Descargalo con:\n"
                f"curl -L -o {self.model_path} {MODEL_URL}"
            )
        if not self.voices_path.exists():
            missing.append(
                f"Falta el archivo de voces en '{self.voices_path}'. Descargalo con:\n"
                f"curl -L -o {self.voices_path} {VOICES_URL}"
            )
        if missing:
            raise KokoroSpanishError("\n\n".join(missing))

    def resolve_voice(self, voice: str) -> str:
        normalized = voice.strip().lower()
        return SPANISH_VOICES.get(normalized, voice)

    def get_kokoro(self) -> Kokoro:
        self.ensure_assets()
        if self._kokoro is None:
            try:
                self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
            except Exception as exc:  # pragma: no cover
                raise KokoroSpanishError(f"No se pudo cargar Kokoro: {exc}") from exc
        return self._kokoro

    def get_g2p(self) -> EspeakG2P:
        if self._g2p is None:
            try:
                self._g2p = EspeakG2P(language="es")
            except Exception as exc:  # pragma: no cover
                raise KokoroSpanishError(
                    f"No se pudo inicializar la fonemizacion espanola: {exc}"
                ) from exc
        return self._g2p

    def list_spanish_voices(self) -> list[str]:
        kokoro = self.get_kokoro()
        return [voice for voice in sorted(kokoro.voices.files) if voice.startswith("e")]

    def validate_voice(self, voice: str) -> str:
        resolved = self.resolve_voice(voice)
        available_voices = sorted(self.get_kokoro().voices.files)
        if resolved not in available_voices:
            raise KokoroSpanishError(
                f"La voz '{voice}' no existe. Prueba una de estas: "
                + ", ".join(self.list_spanish_voices())
            )
        return resolved

    def phonemize(self, text: str) -> str:
        if not text.strip():
            raise KokoroSpanishError("El texto no puede estar vacio.")
        phonemes, _ = self.get_g2p()(text)
        if not phonemes:
            raise KokoroSpanishError("No se pudieron generar fonemas para el texto.")
        return phonemes

    def split_paragraphs(self, text: str) -> list[str]:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
        if not paragraphs:
            raise KokoroSpanishError("El texto no puede estar vacio.")
        return paragraphs

    def chunk_text(self, text: str, initial_chunk_size: int = 220) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_size = 0

        for sentence in sentences:
            if not sentence.strip():
                continue

            sentence = sentence.strip()
            sentence_size = len(sentence)

            if sentence_size > initial_chunk_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk).strip())
                    current_chunk = []
                    current_size = 0
                # Keep full sentences intact to preserve prosody, even when a
                # sentence is longer than the target chunk size.
                chunks.append(sentence)
                continue

            if current_chunk and current_size + sentence_size + 1 > initial_chunk_size:
                chunks.append(" ".join(current_chunk).strip())
                current_chunk = []
                current_size = 0

            current_chunk.append(sentence)
            current_size += sentence_size + 1

        if current_chunk:
            chunks.append(" ".join(current_chunk).strip())

        if not chunks:
            raise KokoroSpanishError("El texto no puede estar vacio.")
        return chunks

    def paragraph_pause(self) -> np.ndarray:
        samples = int(DEFAULT_SAMPLE_RATE * PARAGRAPH_PAUSE_MS / 1000)
        return np.zeros(samples, dtype=np.float32)

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        progress_callback: ProgressCallback | None = None,
    ) -> SynthesisResult:
        if not 0.5 <= speed <= 2.0:
            raise KokoroSpanishError("La velocidad debe estar entre 0.5 y 2.0.")
        resolved_voice = self.validate_voice(voice)
        paragraphs = self.split_paragraphs(text)
        paragraph_chunks = [self.chunk_text(paragraph) for paragraph in paragraphs]
        phoneme_parts: list[str] = []
        audio_parts: list[np.ndarray] = []
        pause = self.paragraph_pause()
        sample_rate = DEFAULT_SAMPLE_RATE
        total_chunks = sum(len(chunks) for chunks in paragraph_chunks)
        chunk_weights = [
            max(len(chunk.strip()), 1)
            for chunks in paragraph_chunks
            for chunk in chunks
        ]
        total_weight = sum(chunk_weights)
        completed_weight = 0
        chunk_index = 0
        try:
            for paragraph_index, chunks in enumerate(paragraph_chunks):
                for chunk in chunks:
                    chunk_weight = max(len(chunk.strip()), 1)
                    chunk_index += 1
                    if progress_callback is not None:
                        current_progress = round(completed_weight / total_weight * 96)
                        progress_callback(
                            current_progress,
                            f"Sintetizando fragmento {chunk_index} de {total_chunks}.",
                        )
                    phonemes = self.phonemize(chunk)
                    audio, sample_rate = self.get_kokoro().create(
                        chunk,
                        voice=resolved_voice,
                        speed=speed,
                        lang="en-us",
                        phonemes=phonemes,
                    )
                    phoneme_parts.append(phonemes)
                    audio_parts.append(audio)
                    completed_weight += chunk_weight
                    if progress_callback is not None:
                        current_progress = round(completed_weight / total_weight * 96)
                        progress_callback(
                            current_progress,
                            f"Sintetizando fragmento {chunk_index} de {total_chunks}.",
                        )
                if paragraph_index < len(paragraph_chunks) - 1:
                    audio_parts.append(pause)
        except Exception as exc:
            raise KokoroSpanishError(
                f"No se pudo sintetizar el audio: {exc}"
            ) from exc
        combined_audio = np.concatenate(audio_parts) if audio_parts else np.array([], dtype=np.float32)
        return SynthesisResult(
            audio=combined_audio,
            sample_rate=sample_rate,
            phonemes="\n\n".join(phoneme_parts),
            voice=resolved_voice,
        )

    async def stream_synthesis(
        self,
        text: str,
        voice: str,
        speed: float,
    ) -> AsyncIterator[bytes]:
        if not 0.5 <= speed <= 2.0:
            raise KokoroSpanishError("La velocidad debe estar entre 0.5 y 2.0.")
        resolved_voice = self.validate_voice(voice)
        paragraphs = self.split_paragraphs(text)
        pause = self.paragraph_pause()
        try:
            for index, paragraph in enumerate(paragraphs):
                phonemes = self.phonemize(paragraph)
                async for audio_chunk, _sample_rate in self.get_kokoro().create_stream(
                    paragraph,
                    voice=resolved_voice,
                    speed=speed,
                    lang="en-us",
                    phonemes=phonemes,
                ):
                    yield float32_to_pcm16_bytes(audio_chunk)
                if index < len(paragraphs) - 1:
                    yield float32_to_pcm16_bytes(pause)
        except Exception as exc:
            raise KokoroSpanishError(
                f"No se pudo transmitir el audio: {exc}"
            ) from exc


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    return pcm16.tobytes()


def pcm16_wav_bytes(audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    pcm16 = float32_to_pcm16_bytes(audio)
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16)
        return buffer.getvalue()


def wav_header(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    data_size = 0xFFFFFFFF
    riff_size = 36 + data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size & 0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
