# Fish Audio Realtime1-Mini Modal Hosting Architecture Design Report

Created: December 17, 2026 | Status: Draft (v1 — Editable)

## 1. Overview & Decision Summary
- **Goal**: Self-host a real-time voice AI on Modal that performs direct inference and tool calling (or offloads heavy reasoning) from raw audio—preserving non-verbal cues such as tone, ambient sounds, and filler/hesitation—without passing through an STT (transcription) stage.
- **Core Approach**: Adopt a 3-component architecture (**Thinker + ATD + commercially licensed TTS**). Avoid co-hosting a general-purpose backend LLM by default, and consolidate everything onto a single **1× H200 SXM (141GB)** GPU first.
- **Cost Optimization Strategy**: Consolidating the official SGLang-Omni reference setup (2× H200, ~$9.98/hr) onto a single **1× H200 (~$4.99/hr)** cuts GPU cost in half while preserving zero intra-node latency. Compressing further to **1× RTX-PRO-6000 (~$3.39/hr)** remains an option if separating TTS.

## 2. Model Selection & Required Components

| Role | Model | Est. VRAM (BF16) | Commercial License | Rationale & Notes |
| :--- | :--- | :--- | :--- | :--- |
| Ear + Brain (Required) | `fishaudio/realtime1-mini-thinker` (35B MoE / 3B active) | ~67 GiB (~72.4 GB) | Community License v1.1 (free under $500K annual revenue) | Handles raw audio → thinking → response text / tool calling. Causal streaming audio encoder (~20s window) + Gated DeltaNet architecture supporting up to 262K tokens. |
| Turn Detection (Required) | `fishaudio/realtime1-mini-atd` (4.86B) | ~9.3 GiB (~9.7 GB) | Community License v1.1 (code is Apache 2.0) | Classifies 8 states (end-of-turn, backchannel, interruption, background speech, etc.) every 320ms. 85.3–92.8% F1 across 10 languages including Japanese. |
| Mouth / TTS (Required) | Selected per use case (see below) | ~0.5–10.3 GB (or external API) | Verify per model | Required separately because Thinker has no audio output decoder. |
| Backend LLM | Not needed by default (external API only for exceptions) | 0 GB | — | Thinker handles reasoning and tool calling directly. Offload only heavy tasks (e.g., deep code analysis, long-document synthesis) asynchronously via tool calls to an external reasoning API. |

### TTS Candidates & License Caveats
- **Top self-hosted choice for production / multilingual (incl. Japanese)**: `Qwen3-TTS` (0.6B / 1.7B, Apache 2.0). ~1.5–4.5 GB VRAM.
- **Ultra-lightweight English-only**: `Kokoro-82M` (Apache 2.0). Under 1 GB VRAM.
- **External TTS API options**: Fish Audio `S3 Pro` / Cartesia / ElevenLabs, etc. Ideal if you want to free up Modal VRAM and maximize voice quality.
- **Official pairs to watch out for**:
  - **Fish Audio `S2-Pro`** (4.6B, ~10.3 GB BF16): Fastest option for initial testing, but licensed under **Fish Audio Research License (non-commercial)**—cannot be used in production.
  - **Fish Audio `Drama 3`** (35B MoE): Commercially usable under $500K annual revenue, but recommends a dedicated 48GB-class GPU and is overkill for real-time dialogue.

## 3. GPU Configuration Comparison (on Modal)
Since the weights for Thinker (~67 GiB) + ATD (~9.3 GiB) alone total ~76.3 GiB (~82 GB), fitting both in BF16 on a single 80GB GPU (A100-80GB / H100) is not feasible.

| Option | Modal GPU Setup | Est. Hourly Rate | Hosted Models | Profile & Best Phase |
| :--- | :--- | :--- | :--- | :--- |
| **Option A: Recommended** | `1× H200 SXM` (141GB) | ~$4.99 / hr | Thinker + ATD + Qwen3-TTS (`S2-Pro` for testing) | Best balance for validation through mid-scale production. Leaves ~50–60 GB for KV cache and CUDA graphs with zero intra-node latency. |
| **Option B: Cost-Optimized** | `1× RTX-PRO-6000` (96GB) + external TTS API (or `1× L4`) | ~$3.39 / hr (+TTS cost, or +$0.74 for L4) | Thinker + ATD (TTS decoupled) | Cuts base compute cost by ~30%. Leaves ~14–19 GB for KV cache (moderate concurrency). Headroom for future NVFP4 quantization. |
| **Option C: High-Concurrency Production** | ATD: `1× L4` / Thinker: `H200 × N` / TTS: `1× L4 × M` | From ~$6.47 / hr | All 3 services decoupled | Suited for dozens to hundreds of concurrent calls with independent autoscaling. |

### Why `1× H200` Is the Best Starting Point
- **Cuts reference cost in half on a single node**: Fits the full stack at half the cost of `2× H200` (30 of 40 layers use Gated DeltaNet linear attention, keeping KV cache growth low).
- **Minimizes MoE latency**: MoE decode speed is memory-bandwidth-bound; H200's HBM3e directly lowers TTFT and amplifies 3-token MTP speculative decoding gains.
- **Zero-hop barge-in**: ATD interruption detection → Thinker generation cancellation → TTS buffer flush all happen inside the same container.

### Break-Even vs. Hosted API ($1.20/hr per session)
- **`1× RTX-PRO-6000` (~$3.39/hr)**: Cheaper than the hosted API at **~3+ continuous concurrent calls**.
- **`1× H200` (~$4.99/hr)**: Cheaper than the hosted API at **~5+ continuous concurrent calls**.

## 4. System Architecture & Processing Flow

### Layer Architecture
- **Client ⇄ Audio Edge Layer (LiveKit or similar WebRTC server)**: Handles acoustic echo cancellation (AEC), packet-loss concealment, and instant playback stop on barge-in. A lightweight CPU agent worker relays 16kHz mono PCM to Modal.
- **Modal Inference Container (`1× H200` / Runtime: `SGLang-Omni` v0.3.0+ or `vLLM-Omni`)**: Exposes an OpenAI Realtime-compatible `/v1/realtime` endpoint.
- **Tool Execution & External API Layer (in orchestrator or FastAPI)**: Intercepts `<tool_call>` blocks, runs DB/RAG lookups or external reasoning APIs, and returns `<tool_response>` to the same session.

### Real-Time Data Flow (Single Turn)
1. **Parallel Fan-Out**: Stream 16kHz PCM audio simultaneously to ATD (320ms chunks, 8-state monitoring) and Thinker's causal encoder (1s blocks, ~13 tokens/s pre-encoding).
2. **Response Start**: As soon as ATD fires `End-of-Turn`, Thinker begins internal reasoning (`<think>`). Set `temperature=0.6` and cap the thinking token budget to prevent latency spikes during live calls.
3. **Branching**:
   - *Normal reply*: Stream generated text clause-by-clause into streaming TTS and send audio chunks back to the client.
   - *Tool call*: On `<tool_call>`, execute the external tool (or backend reasoning API), feed `<tool_response>` back into Thinker, and generate the spoken reply.
4. **Interruption (Barge-in)**: When ATD detects a true interruption (not a backchannel) during playback, immediately discard the TTS stream/queue and cancel Thinker generation.
5. **Context Hygiene**: Strip prior turns' `<think>` blocks from conversation history to prevent context bloat.

## 5. Modal Optimization Checklist
- [ ] Store model weights (>80 GB total) in a `modal.Volume` rather than baking them into the Docker image, and mount the volume at runtime.
- [ ] During development/testing, enable scale-to-zero (`min_containers=0`, `scaledown_window=300`).
- [ ] Test **GPU Memory Snapshot** (alpha) to cut cold-start times (fall back to normal startup + `min_containers=1` if incompatible with SGLang CUDA graphs).
- [ ] Start with `@modal.concurrent(max_inputs=8–16)` and tune concurrency against TTFT and p99 latency.
- [ ] Review the full `fishaudio/realtime1-mini-thinker` `LICENSE` before production launch (Community License v1.1: $500K annual revenue cap, attribution requirement, restrictions on third-party API resale).

## 6. Phased Rollout Roadmap
- **Phase 1 (Validation & Japanese Testing)**: Spin up Thinker + ATD + `S2-Pro` (testing only) on `1× H200` with `SGLang-Omni`. Benchmark tone, hesitation, ambient-sound reasoning, and Japanese accuracy via `/v1/realtime`.
- **Phase 2 (Production & Optimization)**: Swap TTS to `Qwen3-TTS` (Apache 2.0) or an external TTS API. Evaluate downsizing to `1× RTX-PRO-6000` and integrating the LiveKit WebRTC edge layer.

## 7. Open Questions & Editing Notes
- [ ] Real-world Japanese accuracy of Thinker reasoning and tool calling (if insufficient, revisit `Qwen3-Omni-30B-A3B-Thinking`, PolyAI `Dialog-RSN-1.1`, or `Gemini 4 Live`).
- [ ] Final production TTS choice (self-hosted `Qwen3-TTS` vs. external TTS API).
- [ ] Target model for the external heavy-reasoning API tool.
- [ ] Target concurrent sessions and latency budgets (TTFT / time-to-first-audio).
- [ ] Hosting and configuration of the LiveKit / WebRTC edge layer.