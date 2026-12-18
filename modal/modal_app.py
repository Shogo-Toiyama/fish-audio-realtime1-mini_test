"""General-purpose Modal hosts for Fish Audio Realtime1-Mini + Qwen3-TTS.

Separates the three models into independent Modal services so they cold-start
in parallel and scale independently:
  - ThinkerServer (1x H200) : OpenAI-compatible /v1/chat/completions
  - TTSServer     (1x L4)   : /v1/audio/speech and Whisper /v1/audio/transcriptions (GPU snapshot enabled)
  - ATDServer     (1x L4)   : WebSocket /v1/atd/session (GPU snapshot enabled)

All inference parameters are controlled per-request by the external backend
without requiring Modal redeployments.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "fish-realtime1-mini-test"  # the original app with all three services
# Each service also deploys as its own app, so changing one never redeploys (or re-snapshots) the others:
#   FISH_SERVICE=thinker modal deploy modal/modal_app.py   (likewise tts, atd)
# Without FISH_SERVICE this file defines the original three-service app unchanged.
SERVICE_APPS = {"thinker": "fish-rt1-thinker", "tts": "fish-rt1-tts", "atd": "fish-rt1-atd"}
SERVICE = os.environ.get("FISH_SERVICE", "")
if SERVICE and SERVICE not in SERVICE_APPS:
    raise SystemExit(f"FISH_SERVICE must be one of {sorted(SERVICE_APPS)}, not {SERVICE!r}")
VOLUME_NAME = "fish-realtime1-mini-weights"
MODELS_DIR = "/models"
CHECKPOINTS_DIR = f"{MODELS_DIR}/checkpoints"
SGLANG_OMNI_DIR = "/opt/sglang-omni"
FISH_REALTIME_DIR = "/opt/fish-realtime"
SGLANG_PYTHON = "/opt/sglang/bin/python3"
SGLANG_CLI = "/opt/sglang/bin/sgl-omni"
SGLANG_OMNI_COMMIT = "8bacdd22fee93243f64ebc17389e6ec92b9c7089"
FISH_REALTIME_COMMIT = "d87f9aa37c682f95fe477548022e797d77189f22"
PATCHES_DIR = Path(__file__).resolve().parent / "patches"
THINKER_STREAMING_PATCH = "sglang-omni-fish-thinker-streaming.patch"
# Hidden <think> reasoning before each reply. thinker.yaml ships with it off; the server keeps only the
# text after </think>, so the thinking is never spoken, but it delays the first audio. Server-wide only:
# clients can override the factory default with the optional enable_thinking request field.
THINKER_ENABLE_THINKING = False

MODEL_SPECS = {
    "realtime1-mini-atd": {
        "repo_id": "fishaudio/realtime1-mini-atd",
        "revision": "86d58f08907d3c9f304eff936109f586516fb2d2",
    },
    "realtime1-mini-thinker": {
        "repo_id": "fishaudio/realtime1-mini-thinker",
        "revision": "ef956067ef3ec89fc59d9391719b5472854d8a59",
    },
    "qwen3-tts-1.7b-customvoice": {
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "revision": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    },
}

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Shared sglang-omni + fish-realtime base at the pinned commits, without local patches. The ATD runs on this
# base directly, so editing the Thinker patch does not change the ATD image or invalidate its GPU snapshot.
base_image = (
    modal.Image.from_registry("zhaochenyang20/sglang-omni:dev")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
            "SGLANG_OMNI_AUTO_CLONE": "0",
        }
    )
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends git curl sox libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*",
        f"git clone --depth 1 https://github.com/sgl-project/sglang-omni.git {SGLANG_OMNI_DIR}",
        f"git clone --depth 1 https://github.com/fishaudio/fish-realtime.git {FISH_REALTIME_DIR}",
        f"uv pip install --python {SGLANG_PYTHON} --no-deps --no-build-isolation -e {SGLANG_OMNI_DIR}",
        f"uv pip install --python {SGLANG_PYTHON} --no-deps qwen-tts==0.1.1 sox einops",
        f"uv pip install --python {SGLANG_PYTHON} aiohttp av numpy soxr huggingface_hub[hf_transfer]",
    )
    # Pin the source checkouts to the commits verified on 2026-12-17. Appended as its own layer so the
    # cached layers above are reused; on a fresh rebuild it moves the shallow clones back to these commits.
    # sglang-omni is an editable install, so a checkout changes the imported code directly.
    .run_commands(
        f"git -C {SGLANG_OMNI_DIR} fetch -q --depth 1 origin {SGLANG_OMNI_COMMIT}"
        f" && git -C {SGLANG_OMNI_DIR} checkout -q {SGLANG_OMNI_COMMIT}"
        f" && git -C {FISH_REALTIME_DIR} fetch -q --depth 1 origin {FISH_REALTIME_COMMIT}"
        f" && git -C {FISH_REALTIME_DIR} checkout -q {FISH_REALTIME_COMMIT}"
        f" && git -C {SGLANG_OMNI_DIR} rev-parse HEAD && git -C {FISH_REALTIME_DIR} rev-parse HEAD",
    )
)

# ATD image: the unpatched base only (fish-realtime's atd_server does not import the patched sglang-omni code).
atd_image = base_image

# Thinker image (also used by download_models): the base plus the local Thinker streaming patch.
image = (
    base_image
    # Local patch: streamed /v1/chat/completions for the Fish Thinker stage (upstream accepts only stream=false).
    .add_local_file(str(PATCHES_DIR / THINKER_STREAMING_PATCH), f"/opt/patches/{THINKER_STREAMING_PATCH}", copy=True)
    .run_commands(
        f"git -C {SGLANG_OMNI_DIR} apply /opt/patches/{THINKER_STREAMING_PATCH}",
        f"{SGLANG_PYTHON} -c \"import sglang_omni.models.fish_realtime.engine as e; "
        f"assert hasattr(e.FishThinkerScheduler, 'send_speech'); print('THINKER STREAMING PATCH OK')\"",
    )
)

# Dedicated single-process image for faster-qwen3-tts (uses qwen-tts-hf; kept separate from sglang-omni)
tts_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("sox", "libsndfile1", "ffmpeg")
    .pip_install(
        # Pinned to the set verified on L4 + GPU snapshot (2026-12-17); torch 2.15.0 is the CUDA 13.2 build.
        "torch==2.15.0",
        "torchaudio==2.11.1",
        "transformers==5.19.0",
        "faster-qwen3-tts==0.5.4",
        "qwen-tts-hf==0.1.1.post1",
        "accelerate==1.12.0",
        "huggingface_hub==1.33.0",
        "fastapi==0.168.1",
        "uvicorn[standard]==0.58.0",
        "numpy==2.5.5",
    )
    # Whisper weights for the caller transcripts (stt.py), baked into the image (about 1.6 GB).
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; snapshot_download("
        "'openai/whisper-large-v3-turbo', local_dir='/opt/whisper', "
        "allow_patterns=['*.json', '*.txt', 'model.safetensors'])\""
    )
    .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(Path(__file__).resolve().parent / "tts_server.py"), "/opt/tts_server.py", copy=True)
    .apt_install("patch")
    .add_local_file(str(PATCHES_DIR / "faster-qwen3-tts-live.patch"), "/opt/live.patch", copy=True)
    .run_commands(
        "python -c \"import shutil, sysconfig; shutil.copytree(sysconfig.get_path('purelib') + '/faster_qwen3_tts', '/opt/trial/faster_qwen3_tts', ignore=shutil.ignore_patterns('__pycache__'))\"",
        "patch --batch -p1 -d /opt/trial/faster_qwen3_tts -i /opt/live.patch",
        "grep -n live_text /opt/trial/faster_qwen3_tts/model.py",
    )
    .add_local_file(str(Path(__file__).with_name("live_tts.py")), "/opt/live_tts.py", copy=True)
    .add_local_file(str(Path(__file__).with_name("stt.py")), "/opt/stt.py", copy=True)
    # $0 GPU checks: fail the image build if the Mimi RoPE fix does not take effect or Whisper is missing.
    .run_commands(
        'python -c "import sys; sys.path.insert(0, \'/opt\'); import tts_server; tts_server.build_time_check()"',
        'python -c "import sys; sys.path.insert(0, \'/opt\'); import stt; stt.build_time_check()"',
    )
)

if SERVICE:
    # Containers import this module too; baking the variable into the images keeps the same app there.
    image, tts_image, atd_image = (i.env({"FISH_SERVICE": SERVICE}) for i in (image, tts_image, atd_image))

app = modal.App(SERVICE_APPS.get(SERVICE, APP_NAME))


def service(name: str, **options):
    """``app.cls(**options)`` when this deploy includes the service ``name``; otherwise leave the class out."""

    def register(cls):
        return app.cls(**options)(cls) if SERVICE in ("", name) else cls

    return register


def function(name: str, **options):
    def register(fn):
        return app.function(**options)(fn) if SERVICE in ("", name) else fn

    return register


@function(
    "thinker",
    image=image,
    volumes={MODELS_DIR: volume},
    timeout=3600,
    cpu=4,
    memory=16384,
)
def download_models() -> None:
    """Download model checkpoints into the persistent Modal Volume."""
    from huggingface_hub import snapshot_download

    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    for local_name, spec in MODEL_SPECS.items():
        target_dir = f"{CHECKPOINTS_DIR}/{local_name}"
        print(f"Downloading {spec['repo_id']}@{spec['revision']} -> {target_dir}")
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=target_dir,
            token=token,
        )
        print(f"Finished {local_name}")

    volume.commit()
    print("All checkpoints committed to Modal Volume.")


def _wait_http_ok(
    url: str,
    proc: subprocess.Popen[bytes],
    name: str,
    timeout_sec: int = 600,
) -> None:
    """Poll an HTTP endpoint until it returns 200, failing fast if the child exits."""
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None

    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"Service '{name}' exited early with code {code}")

        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc

        time.sleep(2)

    raise TimeoutError(f"Timed out waiting for {url} ({last_err})")


def _log_resource_usage(label: str) -> None:
    """Print GPU and host memory use (sizes what a GPU snapshot has to copy)."""
    for cmd in (
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        ["free", "-g"],
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as exc:  # diagnostics only
            out = f"unavailable: {exc}"
        print(f"[{label}] {' '.join(cmd[:2])}:\n{out}")


def _warm_up_thinker() -> None:
    """Send short requests before the snapshot: the first request on a fresh server takes ~7 s."""
    import json
    import urllib.request

    for stream in (False, True, False):
        body = {
            "model": "fishaudio/realtime1-mini-thinker",
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
            "max_tokens": 16,
            "stream": stream,
        }
        request = urllib.request.Request(
            "http://127.0.0.1:8003/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(request, timeout=120) as resp:
            text = resp.read().decode()
        if '"error"' in text:
            raise RuntimeError(f"Thinker warm-up failed (stream={stream}): {text[:300]}")
        print(f"Thinker warm-up stream={stream}: {time.monotonic() - t0:.2f}s, {len(text)} bytes")


def _stop_proc(proc: subprocess.Popen[bytes] | None, name: str) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        print(f"Stopping {name} ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@service(
    "thinker",
    image=image,
    gpu="H200",
    # GPU snapshot copies device memory into host RAM; 64 GB was killed with exit 137 in Experiment 1.
    memory=196608,
    volumes={MODELS_DIR: volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=1800,
    startup_timeout=900,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=16)
class ThinkerServer:
    """Dedicated 1x H200 host for Fish Audio Realtime1-Mini-Thinker."""

    @modal.enter(snap=True)
    def start_thinker(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

        repo_ckpt = Path(SGLANG_OMNI_DIR) / "checkpoints"
        if repo_ckpt.is_symlink():
            repo_ckpt.unlink()
        elif repo_ckpt.exists():
            raise RuntimeError(f"Unexpected non-symlink directory at {repo_ckpt}")
        repo_ckpt.symlink_to(CHECKPOINTS_DIR)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["HF_HUB_OFFLINE"] = "1"
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"  # Modal: improves Inductor compatibility with snapshots

        cmd = [
            SGLANG_CLI,
            "serve",
            "--config",
            "examples/fish_realtime/thinker.yaml",
            "--thinker.factory.trust_checkpoint_code",
            "true",
            "--thinker.engine.mem_fraction_static",
            "0.85",
            "--model-name",
            "fishaudio/realtime1-mini-thinker",
            "--host",
            "0.0.0.0",
            "--port",
            "8003",
        ]
        if THINKER_ENABLE_THINKING:  # added only when on, so the default launch stays exactly as verified
            cmd += ["--thinker.factory.enable_thinking", "true"]
        print("Starting Thinker on :8003 ...")
        self._proc = subprocess.Popen(cmd, cwd=SGLANG_OMNI_DIR, env=env)
        _wait_http_ok("http://127.0.0.1:8003/v1/models", self._proc, "thinker", timeout_sec=600)
        print("Thinker :8003 is ready.")
        _warm_up_thinker()
        _log_resource_usage("thinker before snapshot")

    @modal.enter(snap=False)
    def check_after_restore(self) -> None:
        t0 = time.monotonic()
        _wait_http_ok("http://127.0.0.1:8003/v1/models", self._proc, "thinker", timeout_sec=300)
        print(f"Thinker :8003 answered after restore in {time.monotonic() - t0:.1f}s.")
        _log_resource_usage("thinker after restore")

    @modal.exit()
    def stop_thinker(self) -> None:
        _stop_proc(getattr(self, "_proc", None), "thinker")

    @modal.web_server(port=8003, startup_timeout=900, requires_proxy_auth=True)
    def serve(self) -> None:
        """Expose OpenAI-compatible Thinker endpoints (/v1/chat/completions, /v1/models)."""
        pass


@service(
    "tts",
    image=tts_image,
    gpu="L4",
    memory=32768,
    volumes={MODELS_DIR: volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=1800,
    startup_timeout=900,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=4)
class TTSServer:
    """Dedicated 1x L4 host for faster-qwen3-tts (single-process ASGI + GPU snapshot)."""

    @modal.enter(snap=True)
    def load_tts(self) -> None:
        import sys

        import torch

        if "/opt" not in sys.path:
            sys.path.insert(0, "/opt")
        from tts_server import apply_rope_theta_fallback

        sys.path.insert(0, "/opt/trial")
        from faster_qwen3_tts import FasterQwen3TTS

        apply_rope_theta_fallback()
        model_dir = f"{CHECKPOINTS_DIR}/qwen3-tts-1.7b-customvoice"
        print(f"Loading FasterQwen3TTS from {model_dir} ...")
        self.model = FasterQwen3TTS.from_pretrained(
            model_dir,
            device="cuda",
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        print("Running CUDA Graph warmup ...")
        self.model.warmup()
        from stt import Whisper

        print("Loading Whisper ...")
        self.whisper = Whisper()
        self.whisper.warmup()
        print("FasterQwen3TTS and Whisper are ready for snapshot.")

    @modal.asgi_app(requires_proxy_auth=True)
    def serve(self):
        """Expose TTS endpoints (/v1/audio/speech, /v1/audio/voices, /health) and /v1/audio/transcriptions."""
        import sys

        if "/opt" not in sys.path:
            sys.path.insert(0, "/opt")
        from tts_server import create_tts_app

        return create_tts_app(self.model, "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", self.whisper)


@service(
    "atd",
    image=atd_image,
    gpu="L4",
    # GPU snapshots copy VRAM (L4: 24 GB) into host RAM on top of the process itself; 16 GB was killed
    # with "Runner was terminated while exceeding its memory request" while creating the snapshot.
    memory=49152,
    volumes={MODELS_DIR: volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=1800,
    startup_timeout=600,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=16)
class ATDServer:
    """Dedicated 1x L4 host for Fish Audio Realtime1-Mini-ATD (GPU snapshot enabled)."""

    @modal.enter(snap=True)
    def start_atd(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["HF_HUB_OFFLINE"] = "1"

        cmd = [
            SGLANG_PYTHON,
            "-m",
            "atd_server.server",
            "--model",
            f"{CHECKPOINTS_DIR}/realtime1-mini-atd",
            "--host",
            "0.0.0.0",
            "--port",
            "9300",
            "--max-sessions",
            "12",
        ]
        print("Starting ATD server on :9300 ...")
        self._proc = subprocess.Popen(cmd, cwd=f"{FISH_REALTIME_DIR}/realtime", env=env)
        _wait_http_ok("http://127.0.0.1:9300/health", self._proc, "atd", timeout_sec=300)
        print("ATD :9300 is ready.")

    @modal.exit()
    def stop_atd(self) -> None:
        _stop_proc(getattr(self, "_proc", None), "atd")

    @modal.web_server(port=9300, startup_timeout=600, requires_proxy_auth=True)
    def serve(self) -> None:
        """Expose ATD WebSocket (/v1/atd/session) and /health."""
        pass
