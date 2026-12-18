"""One full-duplex TTS WebSocket per utterance."""
import asyncio
import queue
import threading

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field


class Voice(BaseModel):
    voice: str = Field(max_length=80)
    language: str = Field(max_length=80)
    instructions: str | None = Field(default=None, max_length=512)
    chunk_size: int = Field(default=8, ge=1, le=32)
    alignment_marks: bool = False


def token_ids(model, text):
    qwen = model.model
    return qwen._tokenize_texts([qwen._build_assistant_text(text)])[0][:, 3:-5]


def embeddings(model, prefix, deltas, consumed=None):
    import torch

    talker = model.model.model.talker
    committed = token_ids(model, prefix)
    text = prefix
    for delta in deltas:
        if delta is None:
            stable = text
        else:
            text += delta
            stable = text.rsplit(" ", 1)[0]
            if stable == text:
                continue
        ids = token_ids(model, stable)
        count = committed.shape[1]
        if not torch.equal(ids[:, :count], committed):
            raise ValueError("Previously consumed text tokens changed")
        if ids.shape[1] > count:
            block = talker.text_projection(talker.get_text_embeddings()(ids[:, count:]))
            rows = block.split(1, dim=1)
            yield from rows[:-1]
            if consumed is not None:
                consumed(len(stable))
            yield rows[-1]
            committed = ids
        if delta is None:
            return


def register_live(app, model, lock, pcm16):
    @app.websocket("/v1/audio/speech/stream")
    async def live(ws: WebSocket):
        await ws.accept()
        pending = queue.Queue()
        stopped = threading.Event()

        def deltas():
            while not stopped.is_set():
                item = pending.get(timeout=60)
                if stopped.is_set():
                    break
                yield item
                if item is None:
                    return
            raise InterruptedError("Client disconnected")

        def generate(config):
            source = deltas()
            text = ""
            leading_chars = 0
            for delta in source:
                if delta is None:
                    break
                combined = text + delta
                text = combined.lstrip()
                leading_chars += len(combined) - len(text)
                if " " in text:
                    break
            if not text:
                return
            prefix, separator, rest = text.partition(" ")

            def continuation():
                if separator:
                    yield separator + rest
                    yield from source
                else:
                    yield None

            consumed_chars = len(prefix)

            def consumed(chars):
                nonlocal consumed_chars
                consumed_chars = chars

            for audio, _, _ in model.generate_custom_voice_streaming(
                text=prefix, speaker=config.voice, language=config.language,
                instruct=config.instructions, chunk_size=config.chunk_size,
                non_streaming_mode=False, live_text=embeddings(model, prefix, continuation(), consumed),
            ):
                if stopped.is_set():
                    return
                yield pcm16(audio), leading_chars + consumed_chars

        async def receive():
            total = 0
            ended = False
            while True:
                msg = await asyncio.wait_for(ws.receive_json(), 90)
                if ended:
                    raise ValueError("Input already ended")
                if msg.get("type") == "end":
                    pending.put(None)
                    ended = True
                elif msg.get("type") == "text" and isinstance(msg.get("text"), str) and msg["text"]:
                    total += len(msg["text"])
                    if total > 16384:
                        raise ValueError("Reply exceeds text limit")
                    pending.put(msg["text"])
                else:
                    raise ValueError("Invalid text input")

        async def synthesize(config):
            async with lock:
                audio = generate(config)
                audio_samples = 0
                try:
                    while True:
                        step = asyncio.create_task(asyncio.to_thread(next, audio, None))
                        try:
                            chunk = await asyncio.shield(step)
                        except asyncio.CancelledError:
                            stopped.set()
                            pending.put(None)
                            await asyncio.gather(step, return_exceptions=True)
                            raise
                        if chunk is None:
                            break
                        pcm, chars = chunk
                        audio_samples += len(pcm) // 2
                        await ws.send_bytes(pcm)
                        if config.alignment_marks:
                            await ws.send_json({"type": "mark", "kind": "text_consumed",
                                                "text_chars": chars, "audio_samples": audio_samples})
                finally:
                    audio.close()
            await ws.send_json({"type": "done"})

        tasks = []
        try:
            config = Voice(**await asyncio.wait_for(ws.receive_json(), 60))
            tasks = [asyncio.create_task(receive()), asyncio.create_task(synthesize(config))]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await ws.send_json({"type": "error", "message": str(exc)[:300]})
            except (RuntimeError, OSError):
                pass
        finally:
            stopped.set()
            pending.put(None)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
