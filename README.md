# Fish Audio Realtime1-Mini Prototype

An interactive voice AI prototype built on **Fish Audio Realtime1-Mini** and **Qwen3-TTS** to evaluate direct raw-audio reasoning, full-duplex turn detection, and natural conversational quality (primarily **English**, with **Italian** support) without an intermediate speech-to-text (STT) stage.

## Overview

- **Direct Audio Understanding**: Listens to raw caller audio directly, preserving non-verbal cues such as tone, hesitation/fillers, and ambient sounds.
- **Full-Duplex Turn Control**: Uses an Audio Turn Detection (ATD) model to detect end-of-turn, backchannels, and user interruptions (barge-in) in real time.
- **Commercially Usable Streaming TTS**: Uses **Qwen3-TTS** (Apache 2.0) for low-latency, multilingual speech synthesis across English, Italian, and other supported languages.

## Models

| Role | Model | Notes |
| :--- | :--- | :--- |
| **Reasoning (Ear + Brain)** | [`fishaudio/realtime1-mini-thinker`](https://huggingface.co/fishaudio/realtime1-mini-thinker) | 35B MoE (3B active) causal audio-reasoning model. Handles raw audio → thinking → response text / tool calling. (Fish Audio Community License v1.1) |
| **Turn Detection** | [`fishaudio/realtime1-mini-atd`](https://huggingface.co/fishaudio/realtime1-mini-atd) | 4.86B multilingual turn detector classifying 8 conversational states every 320 ms. (Fish Audio Community License v1.1) |
| **Speech Synthesis (TTS)** | [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | 1.7B multilingual streaming TTS supporting English, Italian, and 8 other languages with built-in speakers and style instructions. (Apache 2.0) |

## Running the Prototype

The backend serves the web UI and WebSocket locally. In normal mode, it connects to the three models on Modal (`modal/modal_app.py`).

From the repository root, create the Python 3.11 environment and install the backend dependencies once.

```bash
python3.11 -m venv .venv-backend
source .venv-backend/bin/activate
python -m pip install -r backend/requirements.txt
```

In each new terminal, activate the environment and start the backend.

```bash
source .venv-backend/bin/activate
python -m backend.server
```

To try the UI locally without calling Modal, run `python -m backend.server --fake` in the activated environment. This mode uses tones for speech and loudness for turn detection. The real models on Modal incur charges while their containers run and stop about five minutes after the last use.

Two-pass replies are on by default: the first pass answers without thinking or hands off to a second pass that thinks. In fake mode, let the first response finish, then speak again to hear the fake preamble and answer. The real Thinker endpoint needs the request-level thinking patch. Set `THINKER_TWO_PASS=0` to send one plain pass without routing. `THINKER_REASONING_MAX_TOKENS` sets the second pass budget, which defaults to 1800.

With the updated Thinker endpoint, set `BRAVE_SEARCH_API_KEY` in `backend/.env` to enable `web_search` on the local backend. A process environment value takes precedence. The backend owns tool registration, JSON Schema validation and execution. To add a tool, register its name, description, schema and async handler in the backend. The Thinker receives the available definitions with each request. Fake mode uses only injected test tools.

Web research keeps search results for the current call. The Thinker can request a short search or ask `read_article` to inspect relevant pages and search again when the available evidence does not answer a follow-up. Set `ANTHROPIC_API_KEY` for Haiku to select sources, assess evidence and stream the research answer. Page extraction uses the backend's HTML parser. Article text and search results are held in memory for the session.

Open http://127.0.0.1:8080/ in **Chrome**, press **Start call** and allow the microphone. Use headphones.

- The real call streams Thinker text into one Qwen3-TTS WebSocket per reply. The call log records
  `tts_mode=live` in the metrics event. Set `TTS_LIVE=0` to use sentence-based HTTP synthesis.
  With the live English voice, synthesis starts once the first word boundary arrives.
- Voice: Qwen3-TTS speaker `Ryan`, English. The Thinker starts each reply with one emotion tag
  (`[neutral]`, `[happy]`, `[empathetic]`, …). The tag sets the TTS style for the whole reply.
- Every call is logged to `backend/runs/session-*.jsonl` (turn events, segments, latency per reply).
- Settings can be overridden with environment variables (`backend/config.py`): `THINKER_URL`, `TTS_URL`, `ATD_URL`,
  `TTS_VOICE`, `TTS_LANGUAGE`, `THINKER_MAX_TOKENS`, `THINKER_TEMPERATURE`, `MAX_HISTORY_TURNS`, `MAX_HISTORY_AUDIO_S`.
- Run `python -m pytest` in the activated environment to test with local fakes.

## Evaluation Focus

- Naturalness and accuracy in **English** and **Italian**
- Sensitivity to **non-verbal cues** (tone, hesitation, background sounds)
- Responsiveness of **turn-taking and barge-in** (interruption handling)
- End-to-end **response latency**
