"""TTS-only L4 experiment. Run with modal run modal/bench_live_tts.py."""

import io
import json
import queue
import threading
import time
import wave
from pathlib import Path

import modal

from modal_app import CHECKPOINTS_DIR, MODELS_DIR, tts_image, volume

app = modal.App("fish-live-tts-bench")
image = (
    tts_image
    .add_local_python_source("modal_app")
)
OSAKA = (
    "Yes, I know Osaka.",
    "Dotonbori is a famous place there, with lots of lights and food.",
    "Is there a place you like?",
)
PREFIX = "One of my favorite things to do when I visit Osaka is to walk along the river"
TAIL = " and watch the colorful lights reflected in the water."


def render(model, mode, sentences):
    import numpy as np
    import torch

    from live_tts import embeddings

    torch.manual_seed(42)
    chunks = []
    stats = {}
    start = time.perf_counter()

    def elapsed():
        return round((time.perf_counter() - start) * 1000, 2)

    full = " ".join(sentences)
    texts = sentences if mode == "sentences" else [full]
    options = {}
    first_audio = threading.Event()
    pending = queue.Queue()
    producer = None
    if mode == "incremental":
        options["non_streaming_mode"] = False
    if mode in ("live", "gated"):
        prefix = PREFIX if mode == "gated" else full.split(" ")[0]
        texts = [prefix]
        def deltas():
            while True:
                delta = pending.get(timeout=8)
                yield delta
                if delta is None:
                    return

        options.update(non_streaming_mode=False, live_text=embeddings(model, prefix, deltas()))

        def feed():
            if mode == "gated" and not first_audio.wait(5):
                stats["gate_timeout"] = True
            for index in range(len(prefix), len(full), 3):
                time.sleep(0.025)
                stats.setdefault("next_text_ms", elapsed())
                pending.put(full[index:index + 3])
            stats["input_end_ms"] = elapsed()
            pending.put(None)

        producer = threading.Thread(target=feed)
        producer.start()

    for text in texts:
        for audio, rate, timing in model.generate_custom_voice_streaming(
            text=text, speaker="Ryan", language="English", chunk_size=8, max_new_tokens=480, **options
        ):
            assert rate == 24000
            if not len(audio):
                continue
            stats.setdefault("first_pcm_ms", elapsed())
            first_audio.set()
            chunks.append(np.asarray(audio).reshape(-1))
    if producer:
        producer.join()
    stats["wall_ms"] = elapsed()
    samples = np.concatenate(chunks)
    assert np.isfinite(samples).all() and np.max(np.abs(samples)) > 0.01
    stats.update(audio_s=round(len(samples) / 24000, 3), calls=len(texts), chunks=len(chunks))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        wav.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return stats, buffer.getvalue()


@app.function(image=image, gpu="L4", volumes={MODELS_DIR: volume}, timeout=420, memory=32768)
def bench():
    import sys
    import torch

    sys.path[:0] = ["/opt/trial", "/opt"]
    import inspect
    from tts_server import apply_rope_theta_fallback
    from faster_qwen3_tts import FasterQwen3TTS

    print(inspect.getfile(FasterQwen3TTS), flush=True)
    assert "live_text" in inspect.signature(FasterQwen3TTS.generate_custom_voice_streaming).parameters
    apply_rope_theta_fallback()
    model = FasterQwen3TTS.from_pretrained(
        f"{CHECKPOINTS_DIR}/qwen3-tts-1.7b-customvoice", device="cuda",
        dtype=torch.bfloat16, local_files_only=True,
    )
    model.warmup()
    render(model, "full", ["Hello there."])
    results = {}
    for mode in ("sentences", "full", "incremental", "live", "gated"):
        results[mode] = render(model, mode, [PREFIX + TAIL] if mode == "gated" else OSAKA)
        print(mode, results[mode][0], flush=True)
    return results


@app.local_entrypoint()
def main(out_dir: str = "bench_out/live"):
    results = bench.remote()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for mode, (_, audio) in results.items():
        (out / f"{mode}.wav").write_bytes(audio)
    stats = {mode: data[0] for mode, data in results.items()}
    (out / "metrics.json").write_text(json.dumps(stats, indent=2))
    gate = stats["gated"]
    assert "gate_timeout" not in gate and gate["first_pcm_ms"] < gate["next_text_ms"]
    assert stats["live"]["first_pcm_ms"] < stats["live"]["input_end_ms"]
