"""Whisper speech-to-text on the TTS host: POST /v1/audio/transcriptions.

The backend sends each caller turn here after the reply to it has been synthesized, and keeps the text so
that older turns go to the Thinker as text instead of re-uploaded audio. It shares the TTS lock, so a
transcription never runs on the GPU at the same time as speech.
"""

from __future__ import annotations

import asyncio
import base64
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

WHISPER_REPO = "openai/whisper-large-v3-turbo"
WHISPER_DIR = "/opt/whisper"
SAMPLE_RATE = 16000
WINDOW_S = 30  # Whisper's input length; longer turns are cut into windows


class TranscriptionRequest(BaseModel):
    audio: str = Field(..., description="base64 of 16 kHz mono PCM16 little-endian")
    sample_rate: int = SAMPLE_RATE
    language: str | None = "en"  # None lets Whisper detect it


class Whisper:
    def __init__(self, path: str = WHISPER_DIR, device: str = "cuda") -> None:
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            path, dtype=self.dtype, attn_implementation="sdpa",
        ).to(device).eval()

    def transcribe(self, audio: np.ndarray, language: str | None = "en") -> str:
        """``audio``: float32 samples at 16 kHz."""
        import torch

        window = WINDOW_S * SAMPLE_RATE
        texts = []
        for start in range(0, max(len(audio), 1), window):
            piece = audio[start : start + window]
            features = self.processor(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            with torch.inference_mode():
                ids = self.model.generate(
                    features.to(self.device, self.dtype), language=language, task="transcribe",
                )  # capped by the model's max_length (448 tokens), far above 30 s of speech
            texts.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return " ".join(text for text in texts if text)

    def warmup(self) -> None:
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))


def register_stt(app: FastAPI, whisper: Whisper, lock: asyncio.Lock) -> None:
    @app.post("/v1/audio/transcriptions")
    async def transcribe(req: TranscriptionRequest) -> dict:
        if req.sample_rate != SAMPLE_RATE:
            raise HTTPException(status_code=400, detail=f"sample_rate must be {SAMPLE_RATE}")
        try:
            pcm = base64.b64decode(req.audio, validate=True)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"audio is not base64: {error}") from error
        audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        waited = time.perf_counter()
        async with lock:
            started = time.perf_counter()
            text = await asyncio.to_thread(whisper.transcribe, audio, req.language)
        done = time.perf_counter()
        return {"text": text, "audio_s": round(len(audio) / SAMPLE_RATE, 2),
                "wait_ms": round(1000 * (started - waited)), "ms": round(1000 * (done - started))}


def build_time_check() -> None:
    """CPU-only image-build check: the downloaded Whisper files load as a processor."""
    from transformers import AutoProcessor

    AutoProcessor.from_pretrained(WHISPER_DIR)
    print("BUILD CHECK OK: Whisper processor loads from", WHISPER_DIR)
