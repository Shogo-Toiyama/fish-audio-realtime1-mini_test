# Fish Audio Realtime1-Mini Prototype

A real-time, full-duplex voice AI prototype powered by **Fish Audio Realtime1-Mini** and **Qwen3-TTS**. When accessed via the web UI, the system processes live speech directly as raw audio—preserving tone and non-verbal cues—while handling turn-taking, live web research, and streaming speech output.

![System Architecture](docs/architecture.png)

## System Architecture

The live application runs across three layers:

1. **Web Client (`frontend/`)**: Captures microphone input as 16 kHz mono PCM16 using an AudioWorklet, streams it over WebSocket to the backend, plays incoming 24 kHz PCM16 audio chunks via a playback AudioWorklet, and immediately flushes the playback buffer on interruption while reporting exact playback progress (`played_ms`).
2. **Session Orchestrator (`backend/`)**: Runs the per-call state machine (`backend/session.py`). It manages ATD turn events, clips caller audio, maintains conversation history, coordinates two-pass Thinker inference, validates and executes tools, and streams text deltas to TTS.
3. **GPU Inference Services (`modal/`)**: Hosts the speech, turn-detection, and reasoning models as three independent Modal services (`ThinkerServer`, `TTSServer`, `ATDServer`). All inference parameters are controlled per request by the backend.

## Models & Core Components

| Role | Model / Component | Runtime & Hosting | Purpose |
| :--- | :--- | :--- | :--- |
| **Audio Reasoning & Tool Calling** | [`fishaudio/realtime1-mini-thinker`](https://huggingface.co/fishaudio/realtime1-mini-thinker) | `SGLang-Omni` on `1× H200` | 35B MoE (3B active) model that takes raw audio directly and outputs spoken text, `[think]` handoffs, or `<tool_call>` blocks. |
| **Turn Detection** | [`fishaudio/realtime1-mini-atd`](https://huggingface.co/fishaudio/realtime1-mini-atd) | `atd_server` on `1× L4` (GPU Snapshot) | 4.86B streaming detector evaluating 16 kHz audio and playback state every 320 ms to classify turn events (`turn_start`, `eager`, `resumed`, `turn_end`, `backchannel`, etc.). |
| **Speech Synthesis (TTS)** | [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | `faster-qwen3-tts` (CUDA Graphs, single-process ASGI) on `1× L4` (GPU Snapshot) | Apache 2.0 streaming TTS generating 24 kHz PCM16 audio over WebSocket (`live_tts.py`) using speaker `Aiden` by default and a brisk conversational pace instruction. |
| **History Transcription (STT)** | Whisper (`modal/stt.py`) | Co-located on `TTSServer` (`1× L4`) | Transcribes completed caller turns so older turns can be stored as compact text instead of re-uploading raw audio on every turn. |
| **Web Research** | Brave Search + External LLMs (`backend/research.py`, `backend/article.py`) | Backend-orchestrated | Plans search queries (`claude-haiku-5-5` / `gemini-3.1-flash-lite`), fetches web pages, extracts article text, and streams evidence-grounded spoken answers (`claude-haiku-5-5`). |

## What Happens During a Call

### 1. Call Start & Warmup
- Pressing **Start call** opens a WebSocket session between the browser and `backend/server.py`, and establishes a streaming session with `ATDServer` (`/v1/atd/session`).
- The backend warms up the Thinker and tool connections in parallel and plays an initial greeting.

### 2. Continuous Audio & Speculative Early Start
- The browser continuously streams 16 kHz mono PCM16 audio; `ATDServer` classifies turn state every 320 ms.
- On `eager` (~0.6 s before `turn_end`), the backend speculatively starts Thinker inference:
  - If the caller keeps talking (`resumed`), the speculative request is cancelled.
  - If `turn_end` follows, the already-running response is adopted with minimal delay.

### 3. Raw-Audio Input & History Compression
- **Current turn**: Sent to Thinker as raw audio (base64 WAV) so tone, pacing, and non-verbal cues are preserved.
- **Prior turns**: Transcribed into text by Whisper (`modal/stt.py`) so conversation history stays compact within Thinker's 8,192-token context window without re-uploading large audio payloads on every turn.

### 4. Two-Pass Reasoning
- **Pass 1 (`thinking=false`)**: Runs by default to answer straightforward turns with minimal latency.
- **Pass 2 (`thinking=true`)**: When multi-step reasoning is needed, Thinker outputs `[think]` followed by a brief holding sentence, and the backend hands off to a second pass with a larger reasoning token budget.

### 5. Tool Execution & Web Research
- When Thinker emits `<tool_call>` (`web_search` or `read_article`), `backend/tools.py` validates arguments against JSON Schema and dispatches execution.
- `backend/research.py` plans queries, runs Brave Search, extracts article text (`backend/article.py`), keeps search results and extracted pages in session memory for follow-ups, and streams a spoken answer from the retrieved evidence.

### 6. Live Streaming TTS
- Thinker's text deltas are streamed into one persistent `TTSServer` WebSocket per reply (`live_tts.py`).
- Synthesis begins as soon as the first word boundary arrives, streaming 24 kHz PCM16 audio chunks back to the browser's playback AudioWorklet.
- Aiden is the default speaker. Select a different voice in the side panel before or during a call; the choice applies from the next reply and is saved in the browser.

### 7. Interruption Handling (Barge-in)
- If ATD detects `turn_start` while audio is playing, the backend pauses or cancels active Thinker and TTS streams and clears the browser's playback queue.
- Using the browser's reported `played_ms`, the backend trims the assistant's turn in conversation history to only what the caller actually heard (or resumes playback from the paused point if the interruption was brief).

## Repository Layout

- `frontend/` — Browser UI and Web Audio API worklets for PCM capture and playback.
- `backend/` — Real-time session orchestrator, prompt/tool management, and web research pipeline.
- `modal/` — Modal deployment definitions, `faster-qwen3-tts` / live WebSocket TTS server, and Whisper STT endpoint.
- `docs/` — Architecture notes, experiment logs, and design plans.

## Access control

- **Web page**: set `APP_PASSWORD` in `backend/.env`. The page and `/static/` stay public, so `/` shows the orb blurred behind a password prompt; `/api/*` and `/ws` need the session cookie that `POST /login` sets (7 days, derived from the password, so changing the password signs everyone out). Unset = open (local use and `--fake`).
- **Modal services**: all three are deployed with `requires_proxy_auth=True`. Create a token in the Modal dashboard (Settings → Proxy Auth Tokens) and put it in `backend/.env` as `MODAL_PROXY_KEY` (`wk-…`) and `MODAL_PROXY_SECRET` (`ws-…`); the backend sends them as `Modal-Key` / `Modal-Secret`. Redeploy the Modal apps (and re-create the snapshots) for the flag to take effect.
