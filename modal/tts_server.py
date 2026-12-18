"""Single-process OpenAI-compatible FastAPI wrapper for faster-qwen3-tts.

Designed to run inside Modal's @modal.asgi_app() with GPU Memory Snapshots:
the model is loaded and warmed up in @modal.enter(snap=True), avoiding
multi-process IPC overhead and enabling sub-second streaming TTFA.
"""

from __future__ import annotations

import asyncio
import io
import struct
from typing import Any, Iterator

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class SpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech payload with Qwen3-TTS extensions."""

    model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    input: str = Field(..., min_length=1)
    voice: str = "Ryan"
    language: str = "English"
    instructions: str | None = None
    response_format: str = "pcm"  # "pcm" (raw s16le 24kHz) or "wav"
    stream: bool = True
    chunk_size: int = 8
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05
    # Codec frames (12 per second of audio). Caps a generation that fails to stop at the end of the text.
    max_new_tokens: int = Field(2048, ge=16, le=4096)


def apply_rope_theta_fallback() -> None:
    """Fix qwen-tts-hf's ROPE_INIT_FUNCTIONS["default"] for MimiConfig on transformers 5.x.

    qwen-tts-hf registers its own "default" RoPE initializer, which reads
    `config.rope_theta`. transformers' `_init_weights` merges ROPE_INIT_FUNCTIONS
    over each RotaryEmbedding's own default, so MimiRotaryEmbedding ends up calling
    it with a MimiConfig that keeps rope_theta only in `rope_parameters`.
    Must run after `import qwen_tts` and before loading the model.
    """
    import qwen_tts  # noqa: F401  (performs qwen-tts-hf's setdefault registration)
    import qwen_tts._transformers_compat as compat
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    orig = compat._default_rope_parameters
    if getattr(orig, "_rope_theta_fallback", False):
        return

    class _WithTheta:
        def __init__(self, cfg: Any, theta: float) -> None:
            self._cfg = cfg
            self.rope_theta = theta

        def __getattr__(self, name: str) -> Any:
            return getattr(self._cfg, name)

    def patched(config, device=None, seq_len=None, layer_type=None):
        if getattr(config, "rope_theta", None) is None:
            params = getattr(config, "rope_parameters", None) or {}
            config = _WithTheta(config, params.get("rope_theta", 10000.0))
        return orig(config, device, seq_len, layer_type)

    patched._rope_theta_fallback = True  # type: ignore[attr-defined]
    compat._default_rope_parameters = patched
    ROPE_INIT_FUNCTIONS["default"] = patched


def build_time_check() -> None:
    """CPU-only check run during image build: fails the build if the Mimi RoPE fix is ineffective."""
    import torch
    import transformers

    print(f"torch={torch.__version__} cuda_build={torch.version.cuda} transformers={transformers.__version__}")
    apply_rope_theta_fallback()
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Encoder
    from transformers import MimiConfig

    Qwen3TTSTokenizerV2Encoder(MimiConfig())
    print("BUILD CHECK OK: Qwen3TTSTokenizerV2Encoder(MimiConfig()) constructed")


def _float_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _wav_header(sample_rate: int, num_channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Build a streaming WAV header with unknown data length (0xFFFFFFFF)."""
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        0xFFFFFFFF,
    )


def create_tts_app(model: Any, model_name: str, whisper: Any = None) -> FastAPI:
    """Create a FastAPI app bound to a pre-loaded FasterQwen3TTS instance (and Whisper, if given)."""
    app = FastAPI(title="Qwen3-TTS (faster-qwen3-tts)")
    from live_tts import register_live

    lock = asyncio.Lock()  # one GPU job at a time: live speech, batch speech or transcription
    register_live(app, model, lock, _float_to_pcm16_bytes)
    if whisper is not None:
        from stt import register_stt

        register_stt(app, whisper, lock)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "model": model_name, "backend": "faster-qwen3-tts", "stt": whisper is not None}

    @app.get("/v1/audio/voices")
    async def list_voices() -> dict[str, Any]:
        speakers: list[str] = []
        try:
            inner = getattr(model, "model", None)
            if inner is not None and hasattr(inner, "get_supported_speakers"):
                speakers = list(inner.get_supported_speakers())
        except Exception:
            speakers = []
        return {"voices": speakers}

    @app.post("/v1/audio/speech")
    async def create_speech(req: SpeechRequest) -> StreamingResponse:
        fmt = req.response_format.lower()
        if fmt not in {"pcm", "wav"}:
            raise HTTPException(status_code=400, detail=f"Unsupported response_format: {fmt}")

        media_type = "audio/pcm" if fmt == "pcm" else "audio/wav"

        async def audio_stream():
            async with lock:
                gen: Iterator[tuple[np.ndarray, int, dict[str, Any]]] = (
                    model.generate_custom_voice_streaming(
                        text=req.input,
                        speaker=req.voice,
                        language=req.language,
                        instruct=req.instructions,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                        chunk_size=req.chunk_size,
                        max_new_tokens=req.max_new_tokens,
                    )
                )

                header_sent = False

                def _next_chunk() -> tuple[np.ndarray, int, dict[str, Any]] | None:
                    try:
                        return next(gen)
                    except StopIteration:
                        return None

                if fmt == "pcm" or req.stream:
                    while True:
                        item = await asyncio.to_thread(_next_chunk)
                        if item is None:
                            break
                        chunk, sr, _ = item
                        if fmt == "wav" and not header_sent:
                            yield _wav_header(sr)
                            header_sent = True
                        yield _float_to_pcm16_bytes(chunk)
                else:
                    buf = io.BytesIO()
                    sample_rate = 24000
                    while True:
                        item = await asyncio.to_thread(_next_chunk)
                        if item is None:
                            break
                        chunk, sr, _ = item
                        sample_rate = sr
                        buf.write(_float_to_pcm16_bytes(chunk))
                    pcm_data = buf.getvalue()
                    data_size = len(pcm_data)
                    riff_header = struct.pack(
                        "<4sI4s4sIHHIIHH4sI",
                        b"RIFF",
                        36 + data_size,
                        b"WAVE",
                        b"fmt ",
                        16,
                        1,
                        1,
                        sample_rate,
                        sample_rate * 2,
                        2,
                        16,
                        b"data",
                        data_size,
                    )
                    yield riff_header + pcm_data

        return StreamingResponse(audio_stream(), media_type=media_type)

    return app
