"""Settings for one voice-agent session. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

_MODAL = "https://kotagawa-senninn--fish-realtime1-mini-test-{name}-serve.us-east.modal.run"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    thinker_url: str = field(default_factory=lambda: _env("THINKER_URL", _MODAL.format(name="thinkerserver")))
    tts_url: str = field(default_factory=lambda: _env("TTS_URL", _MODAL.format(name="ttsserver")))
    atd_url: str = field(default_factory=lambda: _env("ATD_URL", _MODAL.format(name="atdserver")))

    thinker_model: str = "fishaudio/realtime1-mini-thinker"
    thinker_max_tokens: int = int(_env("THINKER_MAX_TOKENS", "1000"))
    thinker_temperature: float = float(_env("THINKER_TEMPERATURE", "0.6"))

    tts_live: bool = field(default_factory=lambda: _env("TTS_LIVE", "1") != "0")
    tts_voice: str = _env("TTS_VOICE", "Ryan")
    tts_language: str = _env("TTS_LANGUAGE", "English")
    tts_chunk_size: int = 8  # ~0.67 s of audio per streamed chunk (see docs: TTS benchmark)

    # The Thinker context is 8192 tokens (thinker.yaml); keep the prompt well below it.
    max_history_turns: int = int(_env("MAX_HISTORY_TURNS", "6"))
    max_history_audio_s: float = float(_env("MAX_HISTORY_AUDIO_S", "60"))
    turn_audio_lead_ms: int = 320  # caller audio kept before the turn start reported by ATD
    modal_app_name: str = _env("MODAL_APP_NAME", "fish-realtime1-mini-test")
    modal_cli: str = _env("MODAL_CLI", "modal")

    @property
    def atd_ws_url(self) -> str:
        return self.atd_url.replace("https://", "wss://").replace("http://", "ws://") + "/v1/atd/session?sr=16000"
