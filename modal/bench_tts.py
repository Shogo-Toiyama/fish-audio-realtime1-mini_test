"""Benchmark faster-qwen3-tts (Qwen3-TTS 1.7B CustomVoice) on several Modal GPUs.

Measures time to first audio (TTFA) and real-time factor (RTF = audio seconds / wall seconds;
above 1.0 is faster than real time) for several chunk sizes, with and without an `instruct`
style prompt, and returns sample WAVs of each style.

    modal run modal/bench_tts.py                 # L4, A10G and L40S
    modal run modal/bench_tts.py --gpus L4       # one GPU type
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

from modal_app import CHECKPOINTS_DIR, MODELS_DIR, tts_image, volume

app = modal.App("fish-tts-bench")

TEXTS = {
    "short": "Sure, I can help with that.",
    "medium": "That sounds like a great plan. Let me check the schedule and get back to you in a moment.",
    "long": (
        "The lighthouse keeper had lived on the island for almost thirty years, and in all that time "
        "he had never once missed lighting the lamp. Every evening he climbed the spiral stairs, "
        "polished the great lens, and watched the beam sweep across the dark water."
    ),
}
STYLES = {
    "neutral": None,
    "happy": "Speak in a cheerful, excited and upbeat tone.",
    "sad": "Speak slowly in a sad, disappointed voice.",
    "angry": "Speak in an angry, frustrated tone.",
    "calm": "Speak in a calm, gentle and reassuring voice.",
    "whisper": "Whisper softly, as if telling a secret.",
}
SPEAKER, LANGUAGE = "Ryan", "English"


def _run(model, text: str, instruct: str | None, chunk_size: int) -> tuple[dict, "object"]:
    import numpy as np

    t0 = time.perf_counter()
    ttfa = None
    chunks = []
    sr = 24000
    for chunk, sr, _ in model.generate_custom_voice_streaming(
        text=text, speaker=SPEAKER, language=LANGUAGE, instruct=instruct, chunk_size=chunk_size
    ):
        if ttfa is None:
            ttfa = time.perf_counter() - t0
        chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
    wall = time.perf_counter() - t0
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    dur = len(audio) / sr
    return {
        "ttfa_ms": round((ttfa or wall) * 1000),
        "wall_s": round(wall, 3),
        "audio_s": round(dur, 3),
        "rtf": round(dur / wall, 3) if wall else None,
        "chunks": len(chunks),
    }, (audio, sr)


def _bench(gpu_name: str) -> dict:
    import subprocess
    import sys

    import numpy as np
    import soundfile as sf
    import torch

    sys.path.insert(0, "/opt")
    from tts_server import apply_rope_theta_fallback

    from faster_qwen3_tts import FasterQwen3TTS

    apply_rope_theta_fallback()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,clocks.max.sm,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    t0 = time.perf_counter()
    model = FasterQwen3TTS.from_pretrained(
        f"{CHECKPOINTS_DIR}/qwen3-tts-1.7b-customvoice", device="cuda", dtype=torch.bfloat16
    )
    model.warmup()
    load_s = time.perf_counter() - t0
    _run(model, TEXTS["short"], None, 8)  # first-call overheads

    results: dict = {"gpu": gpu_name, "nvidia_smi": smi, "load_and_warmup_s": round(load_s, 1), "runs": []}
    for chunk_size in (4, 8, 12):
        for name, text in TEXTS.items():
            stats, _ = _run(model, text, None, chunk_size)
            results["runs"].append({"chunk_size": chunk_size, "text": name, "style": "neutral", **stats})
    samples: dict[str, bytes] = {}
    for style, instruct in STYLES.items():
        stats, (audio, sr) = _run(model, TEXTS["medium"], instruct, 8)
        results["runs"].append({"chunk_size": 8, "text": "medium", "style": style, **stats})
        buf = io.BytesIO()
        sf.write(buf, np.clip(audio, -1, 1), sr, format="WAV", subtype="PCM_16")
        samples[style] = buf.getvalue()
    # Non-streaming ceiling for comparison.
    t0 = time.perf_counter()
    wavs, sr = model.generate_custom_voice(text=TEXTS["long"], speaker=SPEAKER, language=LANGUAGE)
    wall = time.perf_counter() - t0
    dur = len(np.asarray(wavs[0]).reshape(-1)) / sr
    results["non_streaming_long"] = {"wall_s": round(wall, 3), "audio_s": round(dur, 3), "rtf": round(dur / wall, 3)}
    return {"results": results, "samples": samples}


# modal_app is imported again inside the container, so it has to be shipped with the image.
_common = dict(image=tts_image.add_local_python_source("modal_app"), volumes={MODELS_DIR: volume}, timeout=1200, memory=32768)


@app.function(gpu="L4", **_common)
def bench_l4() -> dict:
    return _bench("L4")


@app.function(gpu="A10G", **_common)
def bench_a10g() -> dict:
    return _bench("A10G")


@app.function(gpu="L40S", **_common)
def bench_l40s() -> dict:
    return _bench("L40S")


@app.local_entrypoint()
def main(gpus: str = "L4,A10G,L40S", out_dir: str = "bench_out") -> None:
    fns = {"L4": bench_l4, "A10G": bench_a10g, "L40S": bench_l40s}
    calls = {g: fns[g].spawn() for g in gpus.split(",")}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for gpu, call in calls.items():
        try:
            data = call.get()
        except Exception as exc:  # report and keep the other GPUs
            print(f"[{gpu}] FAILED: {exc}")
            continue
        (out / f"{gpu}.json").write_text(json.dumps(data["results"], indent=2))
        for style, wav in data["samples"].items():
            (out / f"{gpu}_{style}.wav").write_bytes(wav)
        r = data["results"]
        print(f"\n[{gpu}] {r['nvidia_smi']}  load+warmup {r['load_and_warmup_s']}s")
        print(f"{'chunk':>5} {'text':>6} {'style':>8} {'TTFA ms':>8} {'audio s':>8} {'wall s':>7} {'RTF':>6}")
        for x in r["runs"]:
            print(
                f"{x['chunk_size']:>5} {x['text']:>6} {x['style']:>8} {x['ttfa_ms']:>8} "
                f"{x['audio_s']:>8} {x['wall_s']:>7} {x['rtf']:>6}"
            )
        print("non-streaming long:", r["non_streaming_long"])
