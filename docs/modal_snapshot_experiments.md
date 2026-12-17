# Modal Deployment & GPU Memory Snapshot Experiment Report

Date: December 17, 2026
Target App: `fish-realtime1-mini-test` (`modal/modal_app.py`)

## 1. Summary of Experiments Conducted

### Experiment 1: Single 1× H200 Container (Co-located `sgl-omni` × 2 + ATD, GPU Snapshot ON)
- **Configuration**: Thinker + Qwen3-TTS (`sgl-omni`) + ATD (`atd_server`) inside one `1× H200` container with `enable_memory_snapshot=True` (`enable_gpu_snapshot=True`).
- **Result**: **Failed** during snapshot creation.
- **Root Cause**:
  - All three models reached `ready` on the H200, but taking a GPU memory snapshot across multiple CUDA child processes holding >100 GB VRAM triggered `Failed creating Function memory snapshot` and `Runner killed (SIGKILL), exit code: 137` (system memory limit exceeded).
  - **Revised (Experiment 6)**: the container had only 64 GB host RAM while a GPU snapshot copies device memory into host RAM. With 192 GB RAM, the multi-process `sgl-omni` Thinker snapshots and restores cleanly, so host RAM shortage, not multi-process CUDA, is the most likely cause of the exit 137.

### Experiment 2: Single 1× H200 Container (Sequential Startup, GPU Snapshot OFF)
- **Configuration**: `enable_memory_snapshot=False`, `memory=65536` (64 GB RAM), `thinker.engine.mem_fraction_static=0.65`, `tts_engine.engine.mem_fraction_static=0.09`, `@modal.concurrent(max_inputs=36)`, sequential startup (`Thinker → Qwen3-TTS → ATD → Gateway`).
- **Result**: **Succeeded** (`/health` returned `HTTP/2 200`, `{"ok": true, "services": {"thinker": true, "tts": true, "atd": true}}`).
- **Measured Cold Start Breakdown (Total: `7m 24s` / `444s`)**:
  - Container boot + Thinker (`:8003`): **~3m 19s (~199s)**
  - Qwen3-TTS (`:8005`): **3m 31s (211.31s)** (`pipeline=203.19s`, `http_setup_and_warmup=8.11s`)
  - ATD (`:9300`): **~30s**
  - Reverse Proxy Gateway (`:8000`): **~4s**
- **Takeaway**: Co-locating on one H200 works reliably without GPU snapshots, but sequential initialization sums the startup times of Thinker and TTS (~7.4 min total).

### Experiment 3: 3-Service Split (Parallel Startup) + `sgl-omni` TTS & ATD on L4 (GPU Snapshot ON)
- **GPU Selection Check**:
  - T4 (`sm_75`) lacks hardware `bfloat16` support required by `atd_server` and is outside `sglang-omni`'s supported architectures (`sm_89` Ada / `sm_90` Hopper / `sm_100+` Blackwell). Therefore, **L4 (`sm_89`, 24 GB)** is the minimum viable GPU for the smaller services.
- **Results**:
  - **`ATDServer` (`L4` + GPU Snapshot ON)**: **Succeeded** in **1m 33s** (including initial snapshot capture; `/health` returned `HTTP/2 200`). Single-process PyTorch (`atd_server`) is cleanly compatible with Modal GPU snapshots.
  - **`TTSServer` (`L4` + `sgl-omni` + GPU Snapshot ON)**: **Failed** at snapshot capture (`exit code: 137`). Additionally, `sgl-omni` Qwen3-TTS startup on L4 took **415.94s (~6m 56s)**—roughly 2× slower than on H200 (211.31s).

### Experiment 4: Single-Process `TTSServer` (`FastAPI` + `faster-qwen3-tts` on L4, GPU Snapshot ON)
- **Design Change**: Replaced `sgl-omni` on `TTSServer` with a dedicated single-process ASGI app (`@modal.asgi_app()`, `modal/tts_server.py`) using `faster-qwen3-tts` (StaticCache + CUDA Graphs, streaming PCM16 output).
- **Attempt 1 (`transformers==5.24.1`)**: Failed at model load due to `transformers==5.24.1` breaking `qwen-tts-hf` (`AttributeError: property 'upsample' of 'Qwen3TTSTokenizerV2Encoder' object has no setter`).
- **Attempt 2 (`transformers==5.19.0` + `local_files_only=True` + `max_containers=1`)**:
  - Detected in 25 seconds via active log monitoring and stopped immediately (`modal app stop`).
  - Failed with `AttributeError: 'MimiConfig' object has no attribute 'rope_theta'` in `qwen_tts/_transformers_compat.py`.
- **Root Cause Identified (CPU-only Wheel & Source Inspection)**:
  - Across `transformers` v5.15.1–v5.19.0, `MimiConfig` replaced `rope_theta` with `rope_parameters` (`dict | None`).
  - `qwen-tts-hf` (`0.1.1.post1`) unconditionally reads `config.rope_theta` in `_default_rope_parameters`, causing `MimiModel` initialization to fail regardless of the `transformers` 5.x version. (Experiments 2–3 worked because `sglang-omni` used upstream `qwen-tts==0.1.1` rather than `qwen-tts-hf`.)
- **Call Path (Confirmed in Experiment 5)**: `qwen_tts` registers its own `"default"` entry into `transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS` (via `setdefault`). `PreTrainedModel._init_weights` (`modeling_utils.py:2352`) builds `{"default": module.compute_default_rope_parameters, **ROPE_INIT_FUNCTIONS}`, so the registry entry overrides `MimiRotaryEmbedding`'s own default and is called with the `MimiConfig` of the tokenizer encoder.
- **Planned Fix (Implemented and Verified in Experiment 5)**:
  - Patch `qwen_tts._transformers_compat._default_rope_parameters` (and `ROPE_INIT_FUNCTIONS["default"]`) before `FasterQwen3TTS.from_pretrained()` to fall back to `config.rope_parameters.get("rope_theta", 10000.0)` when `config.rope_theta` is absent.
  - Add a CPU-only `MimiModel(MimiConfig())` initialization check to the `tts_image` build step so compatibility is verified at $0 GPU cost prior to deployment.

---

### Experiment 5: `TTSServer` with the RoPE Fix (`faster-qwen3-tts` on L4, GPU Snapshot ON) — Succeeded
- **Pre-deployment checks ($0 GPU)**:
  - Reproduced the Experiment 4 error locally on CPU (Python 3.11 venv, `transformers==5.19.0`, `qwen-tts-hf==0.1.1.post1`, `faster-qwen3-tts==0.5.4`) by constructing `Qwen3TTSTokenizerV2Model` from the checkpoint's `speech_tokenizer/config.json`.
  - With the fix, the Mimi encoder's `inv_freq` is identical to `MimiRotaryEmbedding.compute_default_rope_parameters` (`rope_theta=10000.0`, `head_dim=64`).
  - Loaded the full checkpoint with `Qwen3TTSModel.from_pretrained` on CPU (7.4 s) and ran `generate_custom_voice` (`Ryan` / `English`): 2.16 s of 24 kHz audio, no NaN.
  - Checked the API calls in `modal/tts_server.py` and `load_tts` against the `faster-qwen3-tts` 0.5.4 source: `from_pretrained` arguments, `warmup()`, the `(chunk, sr, timing)` tuple yielded by `generate_custom_voice_streaming`, and speaker/language validation (case-insensitive).
- **Implementation**:
  - `modal/tts_server.py`: `apply_rope_theta_fallback()` replaces both `qwen_tts._transformers_compat._default_rope_parameters` and `ROPE_INIT_FUNCTIONS["default"]` (replacing only the module attribute has no effect, because the registry holds a reference to the original function). It is called in `load_tts` after `import qwen_tts` and before `FasterQwen3TTS.from_pretrained()`.
  - `build_time_check()` runs during the `tts_image` build: it constructs `Qwen3TTSTokenizerV2Encoder(MimiConfig())` on CPU and fails the build if the fix does not take effect.
  - The Qwen3-TTS checkpoint is pinned to `0c0e3051f131929182e2c023b9537f8b1c68adfe`, the revision already in the Volume.
- **Results (L4)**:

| Step | Result |
|---|---|
| Image build check | `BUILD CHECK OK` (`torch=2.15.0+cu132`) |
| First start + snapshot capture (`/health`) | **34.8 s** (load + CUDA Graph capture + snapshot) |
| Speech on the warm container | TTFB **0.41 s**, 3.28 s of audio |
| Container stopped → **restored from snapshot** | `Restoring Function from memory snapshot.`; TTFB **~10 s** (restore included), 5.92 s of audio |

  - CUDA Graphs captured in `@modal.enter(snap=True)` survive the GPU snapshot and work after restore.
  - TTS cold start: **~416 s** (`sgl-omni` on L4, Experiment 3) → **~10 s**.
  - Harmless warnings: `torch_dtype is deprecated`; `Could not infer sample rate ... defaulting to 24000 Hz` (the output is 24 kHz).
- **Pinned `tts_image` versions** (from `pip freeze` of the verified image): `torch==2.15.0` (CUDA 13.2 build), `torchaudio==2.11.1`, `transformers==5.19.0`, `faster-qwen3-tts==0.5.4`, `qwen-tts-hf==0.1.1.post1`, `accelerate==1.12.0`, `huggingface_hub==1.33.0`, `fastapi==0.168.1`, `uvicorn[standard]==0.58.0`, `numpy==2.5.5`. A rebuild with these pins passed the build check.

### Experiment 6: `ThinkerServer` on H200 with GPU Snapshot (No Memory Release) — Succeeded
- **Investigation before the run**:
  - **Process layout**: `sgl-omni serve` (HTTP and coordinator) → `thinker` stage process (loads the `FishFrontend` audio encoder on the GPU) → `sglang.Engine` scheduler subprocesses. Stages talk over ZMQ `ipc://` sockets. Audio embeddings are moved with `.cpu()` before they are passed to the engine, so no CUDA IPC handles cross processes.
  - **Memory release is available but not wired up**: the image has `torch_memory_saver==0.0.10`, `sglang.Engine` has `release_memory_occupation()` / `resume_memory_occupation()`, and `EngineArgs` passes extra keys through to SGLang (`extra="allow"`). However, the `sgl-omni` HTTP server has no `/release_memory_occupation` route, and `FishThinkerScheduler` has no `admin()` handler (stage admin operations return "unsupported"). Using it would require patching `sglang-omni`.
  - Modal's own SGLang example (`modal.com/docs/examples/sglang_snapshot`) snapshots a multi-process SGLang server using `--enable-memory-saver`, `--enable-weights-cpu-backup` and `/release_memory_occupation`. Modal's docs say only multi-GPU use is "generally incompatible".
  - **Decision**: try the smallest change first (Option A: snapshot as-is with enough host RAM), and keep the `sglang-omni` patch (Option B) as the fallback.
- **Changes (`modal/modal_app.py`)**:
  - `ThinkerServer`: `memory=196608` (192 GB, was 64 GB), `enable_memory_snapshot=True`, `experimental_options={"enable_gpu_snapshot": True}`, startup moved to `@modal.enter(snap=True)`, `TORCHINDUCTOR_COMPILE_THREADS=1` (Modal's recommendation) set in the Thinker process environment.
  - A `@modal.enter(snap=False)` hook checks `/v1/models` after restore, and `_log_resource_usage()` logs `nvidia-smi` and `free -g` before snapshot and after restore.
  - `sglang-omni` is pinned to `8bacdd22fee93243f64ebc17389e6ec92b9c7089` and `fish-realtime` to `d87f9aa37c682f95fe477548022e797d77189f22` (the commits in the previously built image). This is an appended image layer that runs `git fetch` and `git checkout`, so the cached layers above it are reused.
- **Results (H200)**:

| Run | What happened | Request → response |
|---|---|---|
| 1 | Normal start (~3m 14s; pipeline ready in 169 s) + snapshot capture (~57 s) | ~4m 15s |
| 2 | Modal captured the snapshot again (Modal docs: GPU Functions need 2–3 snapshots per GPU type) | 258 s |
| 3 | **Restored from snapshot** (`Restoring Function from memory snapshot.`) | **24.2 s** |

  - On run 3, restore to Thinker answering `/v1/models` took **~13 s** (04:49:34 → 04:49:47). The chat completion returned the same output ("Hello!") as before the snapshot.
  - Thinker cold start: **~199 s → ~24 s**, faster than the earlier 40–90 s estimate (see Section 2).
  - **VRAM in use: 71.5 GB of 143.8 GB**, both before snapshot and after restore. With `max_total_tokens: 8192` (from `thinker.yaml`) the KV pool is capped, so `mem_fraction_static=0.85` does not allocate ~120 GB as feared.
  - Startup breakdown (run 1): weight shards loaded in 34 s (15 shards); piecewise CUDA Graph capture of 58 prefill shapes took ~45 s.
  - A web request that takes longer than 150 s gets `HTTP 303` from Modal (use `curl -L`). This is not an error.
- **Open observation**: a 3-token chat completion takes **6.5–7.8 s** of execution, also on a warm container before any snapshot. This is not caused by snapshots, but it matters for realtime use and needs investigation.

---

## 2. Outcome of the Previous Thinker Plan
- **Step 1 (parallel 3-service cold start without snapshot)**: not run as a separate test; superseded by Experiment 6.
- **Step 2 (SGLang `/release_memory_occupation` before snapshot)**: not needed. It would also require patching `sglang-omni` (see Experiment 6). It stays the fallback if plain snapshots become unreliable; note that with `enable_weights_cpu_backup` the ~72 GB of weights would still be in the CPU-memory snapshot, so the restored data size would barely shrink.
- **Step 3 (fallback without snapshot)**: not needed.
- **Estimate vs. measurement**: estimated 40–90 s restore for Thinker; measured ~24 s from request to first response.

## 3. Current State (2026-12-17)

| Service | GPU | Host RAM | Snapshot | Cold start (from snapshot) |
|---|---|---|---|---|
| `ThinkerServer` (`sgl-omni`) | H200 | 192 GB | GPU snapshot | ~24 s (was ~199 s) |
| `TTSServer` (`faster-qwen3-tts`) | L4 | 32 GB | GPU snapshot | ~10 s (was ~416 s on L4 with `sgl-omni`) |
| `ATDServer` (`atd_server`) | L4 | 16 GB | GPU snapshot | Not re-measured; the image gained the pinning layer, so its snapshot will be recreated |

- **Still unpinned**: the base image `zhaochenyang20/sglang-omni:dev` is a mutable tag. The `uv pip install ... aiohttp av numpy soxr huggingface_hub[hf_transfer]` layer has no versions. Both would change on a full rebuild; pinning the base image by digest is recommended.

## 4. Next Steps
1. Measure the 3 services cold-starting together, and the end-to-end latency of the whole pipeline after restore.
2. Investigate why a short Thinker chat completion takes ~7 s per request.
3. Re-measure the ATD snapshot restore after the image change.
4. Pin the `sglang-omni` base image by digest.
