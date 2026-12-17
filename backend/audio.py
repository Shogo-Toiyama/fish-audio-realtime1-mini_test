"""Audio helpers: PCM16 conversions, resampling, WAV encoding and the caller's audio buffer."""

from __future__ import annotations

import base64
import io
import wave

import numpy as np
import soxr

CALLER_RATE = 16000  # ATD and the Thinker take 16 kHz mono PCM16
AGENT_RATE = 24000  # Qwen3-TTS speaks 24 kHz mono PCM16


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio.astype(np.float32, copy=False)
    return soxr.resample(audio.astype(np.float32, copy=False), src_rate, dst_rate).astype(np.float32)


def read_wav(path: str, rate: int) -> np.ndarray:
    """Read a PCM16 WAV file as mono float32 at ``rate``."""
    with wave.open(path, "rb") as source:
        channels, width, src_rate = source.getnchannels(), source.getsampwidth(), source.getframerate()
        frames = source.readframes(source.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return resample(audio, src_rate, rate)


def wav_bytes(pcm: bytes, rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as sink:
        sink.setnchannels(channels)
        sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(pcm)
    return buf.getvalue()


def wav_base64(pcm: bytes, rate: int = CALLER_RATE) -> str:
    return base64.b64encode(wav_bytes(pcm, rate)).decode("ascii")


class CallerAudio:
    """Every sample the caller has sent, addressable by milliseconds since the call began."""

    def __init__(self, keep_s: float = 180.0) -> None:
        self.buffer = bytearray()
        self.dropped = 0  # samples discarded from the front
        self.keep = int(keep_s * CALLER_RATE)

    @property
    def end_ms(self) -> int:
        return (self.dropped + len(self.buffer) // 2) * 1000 // CALLER_RATE

    def push(self, pcm: bytes) -> None:
        self.buffer += pcm
        excess = len(self.buffer) // 2 - self.keep
        if excess > 0:
            del self.buffer[: 2 * excess]
            self.dropped += excess

    def slice(self, start_ms: int, end_ms: int) -> bytes:
        """PCM16 between two call times (clamped to what is still kept)."""
        start = max(0, start_ms * CALLER_RATE // 1000 - self.dropped)
        end = max(start, end_ms * CALLER_RATE // 1000 - self.dropped)
        return bytes(self.buffer[2 * start : 2 * end])
