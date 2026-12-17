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

> **TBD**: Instructions for starting the local backend and frontend UI will be added once the test app is ready.

## Evaluation Focus

- Naturalness and accuracy in **English** and **Italian**
- Sensitivity to **non-verbal cues** (tone, hesitation, background sounds)
- Responsiveness of **turn-taking and barge-in** (interruption handling)
- End-to-end **response latency**
