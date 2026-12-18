"""Settings for one voice-agent session. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

# One Modal app per service (modal/modal_app.py with FISH_SERVICE): fish-rt1-<service>, class <Service>Server.
_MODAL = "https://kotagawa-senninn--fish-rt1-{service}-{service}server-serve.us-east.modal.run"
# The Thinker stays on the original three-service app until its own app is deployed (with the cache work).
_MODAL_ORIGINAL = "https://kotagawa-senninn--fish-realtime1-mini-test-{name}-serve.us-east.modal.run"

TTS_VOICES = {
    "Aiden": "English",
    "Ryan": "English",
    "Vivian": "Chinese",
    "Serena": "Chinese",
    "Uncle_Fu": "Chinese",
    "Dylan": "Chinese (Beijing)",
    "Eric": "Chinese (Sichuan)",
    "Ono_Anna": "Japanese",
    "Sohee": "Korean",
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _secret(name: str) -> str:
    value = os.environ.get(name)
    if value is None:
        value = dotenv_values(Path(__file__).with_name(".env"), interpolate=False).get(name)
    return (value or "").strip()


@dataclass
class Settings:
    thinker_url: str = field(default_factory=lambda: _env("THINKER_URL", _MODAL_ORIGINAL.format(name="thinkerserver")))
    tts_url: str = field(default_factory=lambda: _env("TTS_URL", _MODAL.format(service="tts")))
    atd_url: str = field(default_factory=lambda: _env("ATD_URL", _MODAL.format(service="atd")))

    thinker_model: str = "fishaudio/realtime1-mini-thinker"
    thinker_max_tokens: int = int(_env("THINKER_MAX_TOKENS", "1000"))
    brave_search_api_key: str = field(default_factory=lambda: _secret("BRAVE_SEARCH_API_KEY"), repr=False)
    anthropic_api_key: str = field(default_factory=lambda: _secret("ANTHROPIC_API_KEY"), repr=False)
    gemini_api_key: str = field(default_factory=lambda: _secret("GEMINI_API_KEY"), repr=False)
    research_model: str = _env("RESEARCH_MODEL", "claude-haiku-5-5")  # writes the spoken search answer
    research_plan_model: str = _env("RESEARCH_PLAN_MODEL", "gemini-3.1-flash-lite")
    # anthropic (Haiku plans the queries) | gemini (Gemini, backed up by Haiku when slow) | auto | none
    research_planner: str = _env("RESEARCH_PLANNER", "anthropic")
    thinker_temperature: float = float(_env("THINKER_TEMPERATURE", "0.6"))
    # Two-pass replies (a fast pass that may hand off to a thinking pass). THINKER_TWO_PASS=0 sends one plain pass.
    thinker_two_pass: bool = field(default_factory=lambda: _env("THINKER_TWO_PASS", "1") == "1")
    # Send the turn to the Thinker at the detector's "eager" signal (about 0.6 s before turn_end) and keep it if
    # the turn really ends there; cancelled when the caller keeps talking. THINKER_EARLY_START=0 waits for turn_end.
    thinker_early_start: bool = field(default_factory=lambda: _env("THINKER_EARLY_START", "1") != "0")
    # A tiny request when a call starts, so the first reply does not pay the server's first-request cost.
    thinker_warmup: bool = field(default_factory=lambda: _env("THINKER_WARMUP", "1") != "0")
    thinker_reasoning_max_tokens: int = int(_env("THINKER_REASONING_MAX_TOKENS", "1800"))

    tts_live: bool = field(default_factory=lambda: _env("TTS_LIVE", "1") != "0")
    tts_emotions: bool = field(default_factory=lambda: _env("TTS_EMOTIONS", "0") == "1")
    # Sent as the TTS instruction on every request: without it the voice sometimes reads at about
    # 10 characters per second instead of 14-16. Set TTS_PACE="" to send no pace instruction.
    tts_pace: str = _env("TTS_PACE", "Speak at a brisk, lively conversational pace with short pauses")
    greet_on_start: bool = field(default_factory=lambda: _env("GREET_ON_START", "1") != "0")
    tts_voice: str = _env("TTS_VOICE", "Aiden")
    tts_language: str = _env("TTS_LANGUAGE", "English")
    tts_chunk_size: int = 8  # ~0.67 s of audio per streamed chunk (see docs: TTS benchmark)

    # The Thinker context is 8192 tokens (thinker.yaml); keep the prompt well below it.
    max_history_turns: int = int(_env("MAX_HISTORY_TURNS", "6"))
    # Caller transcripts (Whisper on the TTS host). Earlier turns go to the Thinker as text, which is about a tenth
    # of the tokens of their audio and needs no upload; only the current turn is audio. HISTORY_AUDIO_TURNS=1 also
    # keeps the previous turn as audio (its tone), at roughly twice the upload.
    stt_enabled: bool = field(default_factory=lambda: _env("STT", "1") != "0")
    stt_url: str = _env("STT_URL", "")  # empty: the TTS host
    stt_language: str = _env("STT_LANGUAGE", "en")  # empty: Whisper detects the language
    history_audio_turns: int = int(_env("HISTORY_AUDIO_TURNS", "0"))
    # Every request re-uploads the history audio (base64 WAV, about 43 KB a second); at 60 s the upload took up
    # to 2.6 s on a home connection, so only the most recent turns keep their audio.
    max_history_audio_s: float = float(_env("MAX_HISTORY_AUDIO_S", "20"))
    turn_audio_lead_ms: int = 320  # caller audio kept before the turn start reported by ATD
    # Hangup stops the running containers of these apps.
    modal_app_names: tuple[str, ...] = tuple(
        name.strip() for name in _env("MODAL_APP_NAMES", "fish-realtime1-mini-test,fish-rt1-tts,fish-rt1-atd").split(",")
        if name.strip())
    modal_cli: str = _env("MODAL_CLI", "modal")

    # Password for the web page (login form). Empty: no login, for local use and the fakes.
    app_password: str = field(default_factory=lambda: _secret("APP_PASSWORD"), repr=False)
    # Modal proxy auth token (Modal dashboard > Settings > Proxy Auth Tokens), sent to the three Modal services,
    # which reject requests without it once deployed with requires_proxy_auth. Empty: send nothing.
    modal_proxy_key: str = field(default_factory=lambda: _secret("MODAL_PROXY_KEY"), repr=False)
    modal_proxy_secret: str = field(default_factory=lambda: _secret("MODAL_PROXY_SECRET"), repr=False)

    @property
    def modal_headers(self) -> dict[str, str]:
        if not (self.modal_proxy_key and self.modal_proxy_secret):
            return {}
        return {"Modal-Key": self.modal_proxy_key, "Modal-Secret": self.modal_proxy_secret}

    @property
    def atd_ws_url(self) -> str:
        return self.atd_url.replace("https://", "wss://").replace("http://", "ws://") + "/v1/atd/session?sr=16000"
