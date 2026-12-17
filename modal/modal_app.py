"""General-purpose Modal host for Fish Audio Realtime1-Mini + Qwen3-TTS.

Hosts three independent, commercially usable model endpoints on a single
1x H200 SXM (141 GB) GPU behind a thin path-based reverse proxy (port 8000):
  - /thinker/v1/* : Fish Audio Realtime1-Mini-Thinker (OpenAI-compatible chat)
  - /tts/v1/*     : Qwen3-TTS-12Hz-1.7B-CustomVoice (OpenAI-compatible speech)
  - /atd/*        : Fish Audio Realtime1-Mini-ATD (WebSocket turn detection)

All inference parameters (prompts, temperature, tools, voice, language,
instructions, turn-detection thresholds) are controlled per-request by the
external backend without requiring Modal redeployments.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "fish-realtime1-mini-test"
VOLUME_NAME = "fish-realtime1-mini-weights"
MODELS_DIR = "/models"
CHECKPOINTS_DIR = f"{MODELS_DIR}/checkpoints"
SGLANG_OMNI_DIR = "/opt/sglang-omni"
FISH_REALTIME_DIR = "/opt/fish-realtime"
SGLANG_PYTHON = "/opt/sglang/bin/python3"
SGLANG_CLI = "/opt/sglang/bin/sgl-omni"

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
        "revision": "main",
    },
}

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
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
    .add_local_file(str(Path(__file__).resolve().parent / "gateway.py"), "/opt/gateway.py")
)

app = modal.App(APP_NAME)


@app.function(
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
    procs: list[tuple[str, subprocess.Popen[bytes]]],
    timeout_sec: int = 600,
) -> None:
    """Poll an HTTP endpoint until it returns 200, failing fast if any child exits."""
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None

    while time.monotonic() < deadline:
        for name, proc in procs:
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f"Service '{name}' exited early with code {code}")

        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc

        time.sleep(3)

    raise TimeoutError(f"Timed out waiting for {url} ({last_err})")


@app.cls(
    image=image,
    gpu="H200",
    memory=65536,
    volumes={MODELS_DIR: volume},
    min_containers=0,
    scaledown_window=300,
    timeout=1800,
    startup_timeout=900,
)
@modal.concurrent(max_inputs=36)
class ModelServer:
    """Single-H200 host exposing Thinker, Qwen3-TTS, and ATD via a general proxy."""

    @modal.enter()
    def start_services(self) -> None:
        """Start all three GPU model servers and the reverse proxy gateway."""
        self._procs: list[tuple[str, subprocess.Popen[bytes]]] = []

        # Link /opt/sglang-omni/checkpoints -> /models/checkpoints for relative YAML paths
        repo_ckpt = Path(SGLANG_OMNI_DIR) / "checkpoints"
        if repo_ckpt.is_symlink():
            repo_ckpt.unlink()
        elif repo_ckpt.exists():
            raise RuntimeError(f"Unexpected non-symlink directory at {repo_ckpt}")
        repo_ckpt.symlink_to(CHECKPOINTS_DIR)

        base_env = os.environ.copy()
        base_env["CUDA_VISIBLE_DEVICES"] = "0"

        offline_env = base_env.copy()
        offline_env["HF_HUB_OFFLINE"] = "1"

        # 1. Thinker (:8003) — OpenAI-compatible /v1/chat/completions
        thinker_cmd = [
            SGLANG_CLI,
            "serve",
            "--config",
            "examples/fish_realtime/thinker.yaml",
            "--thinker.factory.trust_checkpoint_code",
            "true",
            "--thinker.engine.mem_fraction_static",
            "0.65",
            "--model-name",
            "fishaudio/realtime1-mini-thinker",
            "--host",
            "127.0.0.1",
            "--port",
            "8003",
        ]
        print("Starting Thinker on :8003 ...")
        self._procs.append(
            ("thinker", subprocess.Popen(thinker_cmd, cwd=SGLANG_OMNI_DIR, env=offline_env))
        )
        _wait_http_ok("http://127.0.0.1:8003/v1/models", self._procs, timeout_sec=600)
        print("Thinker :8003 is ready.")

        # 2. Qwen3-TTS 1.7B CustomVoice (:8005) — OpenAI-compatible /v1/audio/speech
        tts_cmd = [
            SGLANG_CLI,
            "serve",
            "--model-path",
            f"{CHECKPOINTS_DIR}/qwen3-tts-1.7b-customvoice",
            "--config",
            "examples/configs/qwen3_tts_1_7b_customvoice.yaml",
            "--model-name",
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "--tts_engine.engine.mem_fraction_static",
            "0.09",
            "--host",
            "127.0.0.1",
            "--port",
            "8005",
        ]
        print("Starting Qwen3-TTS on :8005 ...")
        self._procs.append(
            ("qwen3-tts", subprocess.Popen(tts_cmd, cwd=SGLANG_OMNI_DIR, env=offline_env))
        )
        _wait_http_ok("http://127.0.0.1:8005/health", self._procs, timeout_sec=600)
        print("Qwen3-TTS :8005 is ready.")

        # 3. ATD Turn Detector (:9300) — WebSocket /v1/atd/session
        atd_cmd = [
            SGLANG_PYTHON,
            "-m",
            "atd_server.server",
            "--model",
            f"{CHECKPOINTS_DIR}/realtime1-mini-atd",
            "--port",
            "9300",
            "--max-sessions",
            "12",
        ]
        print("Starting ATD server on :9300 ...")
        self._procs.append(
            (
                "atd",
                subprocess.Popen(
                    atd_cmd,
                    cwd=f"{FISH_REALTIME_DIR}/realtime",
                    env=offline_env,
                ),
            )
        )
        _wait_http_ok("http://127.0.0.1:9300/health", self._procs, timeout_sec=300)
        print("ATD :9300 is ready.")

        # 4. Public HTTP/WebSocket reverse proxy (:8000)
        gateway_cmd = [SGLANG_PYTHON, "/opt/gateway.py"]
        print("Starting reverse proxy gateway on :8000 ...")
        self._procs.append(("gateway", subprocess.Popen(gateway_cmd)))
        _wait_http_ok("http://127.0.0.1:8000/health", self._procs, timeout_sec=60)
        print("Gateway :8000 is ready.")

    @modal.exit()
    def stop_services(self) -> None:
        for name, proc in reversed(getattr(self, "_procs", [])):
            if proc.poll() is None:
                print(f"Stopping {name} ...")
                proc.terminate()
        for _, proc in getattr(self, "_procs", []):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    @modal.web_server(port=8000, startup_timeout=900)
    def serve(self) -> None:
        """Expose /thinker/*, /tts/*, /atd/*, and /health on port 8000."""
        pass
