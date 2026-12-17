# Plan: streaming Thinker text into Qwen3-TTS as it arrives

2026-12-17. First target: Ryan / English / CustomVoice 1.7B, a single call on a Modal L4. The synthesis is initialized once per reply, and the model state and audio decoder history carry across sentences.

## Baseline

Taken from the 8 files session-20261217-053338 to 054841 in backend/runs: the 16 replies with finish_reason stop and a first_audio_ms. 10 replies had more than one segment. Each row is its own median, not a benchmark under identical conditions.

| Span | Median | Osaka, 3 sentences |
| --- | ---: | ---: |
| End of turn detected → first text delta | 1076.5 ms | 1639 ms |
| First delta → first speakable segment extracted | 140.5 ms | 160 ms |
| Segment extracted → first PCM received | 751 ms | 784 ms |
| End of turn detected → first PCM received | 1813.5 ms | 2583 ms |

The first delta includes the emotion tag. How much time can actually be saved depends on tag parsing, token settling and generating the first audio chunk. When the browser starts playing is measured separately.

## Candidate implementations

- First choice: extend [faster-qwen3-tts 0.5.4](https://pypi.org/project/faster-qwen3-tts/0.5.4/). Checked in the released wheel: model.py lines 718–775 and 1230–1332, streaming.py lines 60–155. By default, CustomVoice puts the whole text into the initial input. With non_streaming_mode=False, the text after the start is fed one generation step at a time, but the remaining embeddings are fixed before the call and an EOS is appended at the end. Replace the source of that input. The input is added outside the CUDA Graph, so test on the real hardware whether the graph can be reused.
- [keless's LiveTextSource](https://github.com/keless/Qwen3-TTS-streaming-input#streaming-text-input) is a reference for handling waits for input. It is a separate inference implementation, so the current speedups and snapshots would need re-verification. Its sample plays audio on the server, so sending PCM for the call is also needed.
- The [vLLM-Omni development version](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/) supports one request per utterance with the combination CustomVoice + MRv2, English, commitment, incremental and PCM streaming. In the [stable docs](https://docs.vllm.ai/projects/vllm-omni/en/stable/serving/speech_api/), commitment is independent per segment. If the first choice is hard to make work for quality or maintenance reasons, pin the development commit that supports this and check memory use and restore time on the L4.

## 1. Verify inference alone (1–2 person-days)

### Measured on 2026-12-17

[Modal L4 run](https://modal.com/apps/kotagawa-senninn/main/ap-yOXvw9vIkQMlUWcSWdJpxS). Re-run with `modal run modal/bench_live_tts.py`. The patch was applied only to an experimental copy. Ryan / English, no style instruction, seed 42, chunk_size 8, one measurement each after warm-up. Audio and measurements are saved in bench_out/live/. Times are measured from the start of the test inside the GPU container and include no network or playback wait.

| WAV | Input | First PCM | Audio length | Syntheses |
| --- | --- | ---: | ---: | ---: |
| sentences | The 3 Osaka sentences synthesized one by one | 552 ms | 9.20 s | 3 |
| full | The whole text in the initial input | 580 ms | 8.40 s | 1 |
| incremental | The whole text prepared in advance, consumed step by step | 393 ms | 9.12 s | 1 |
| live | Starts with "Yes," then 3 characters added about every 25 ms | 420 ms | 8.96 s | 1 |
| gated | First half without a period given; second half held back until the first PCM | 386 ms | 8.72 s | 1 |

In live, the input finished at 925 ms. In gated, the rest of the input started at 411 ms. The script checked the order in both. Whisper tiny.en recovered the second half of gated. In the Osaka example, recognition of "Dotonbori" varied across all methods; otherwise no obvious dropped or repeated words were found. Naturalness and the pronunciation of proper nouns need a listening test. This check covered only short, fixed English input, and the start was given as already-settled words. Handling arbitrary input deltas and barge-in is verified in the next stage.

### How to verify

- Extend modal/bench_tts.py, reusing the model Volume, the RoPE workaround and the pinned versions in the experimental image. Keep the diff in modal/patches and check at build time that it applies.
- With the same text, speaker and instruction, compare: the current per-sentence synthesis, the whole text at once, the step-by-step mode with the whole text prepared, and step-by-step input with delays. First confirm that the step-by-step mode with the whole text prepared keeps Ryan's voice and pronunciation. If it degrades badly, hold off on the network implementation.
- Re-tokenize the Thinker's text deltas on the Qwen side. Hold back the unsettled tail, initialize with the settled leading tokens, then feed embeddings into the same generation loop. Check that the result matches the token sequence of the whole text for arbitrary splits, whitespace, contractions, numbers and "Dotonbori".
- While waiting for input, pause generation. On the end notice, settle the remainder, send the text EOS exactly once, then generate with PAD until the audio ends. Suppress an audio EOS before the text EOS has been consumed.
- Send the first half of a long sentence, hold back the second half, and observe the first PCM. After the rest arrives, measure that nothing is duplicated or dropped and that initialization happened once. For short sentences, the whole text arriving first must also work.

## 2. Connect it to the call (1–2 person-days)

- Add a [Modal ASGI WebSocket](https://modal.com/docs/guide/webhooks#websockets) to modal/tts_server.py. Connect from backend/clients.py, set the speaker, language and instruction, send text in order, and close the input with end. Receive PCM16 / 24 kHz in parallel and finish on done. Overlap opening the connection with the Thinker starting up.
- In backend/speech.py, strip emotion tags that arrive split across deltas and use only the leading instruction. Forward the body text immediately, keeping whitespace. In backend/session.py, make the on-screen segment boundaries independent of speech synthesis.
- Run on the GPU as a single worker inside the existing lock. Keep receiving separate, and handle the queue limit, the input wait deadline and disconnects. On abort, keep this order: release the wait, stop the worker, release the lock. Check the maximum generation length from the 2048 static cache limit and the initial input length, and do not treat reaching the limit as a normal finish.

## 3. Comparison tests (1 person-day)

Tracking which words the caller heard, barge-in handling and the repeated barge-in tests moved to [thinking_tools_bargein_plan.md](thinking_tools_bargein_plan.md) (sections 5 and 6). This plan only has to provide what they need from the TTS side: an alignment mark with each PCM chunk (`{"type": "mark", "text_chars": N, "audio_samples": M}`), and a clean stop when the input is cancelled.

- In simulated calls, verify split tags, no tag, empty input, stalled input and disconnects mid-reply. Only failures before the first PCM may be retried automatically on the old HTTP path. Once playback has started, do not resend from the beginning.
- Compare 20 English examples, 3 times each, including the Osaka example, short backchannels, long explanations, questions and cheerful replies. Record the median and p95 of the first PCM, dropouts, missed words and voice changes at sentence boundaries. Start with chunk_size=8 fixed, then measure the effect of making only the first chunk smaller.
- Provisional acceptance criteria: sentence boundaries sound more natural in a majority of multi-sentence examples; the median first PCM gets worse by no more than 100 ms; and zero dropouts or duplicates during the tests. Re-run after an L4 snapshot restore. Evaluate with a setting that can switch back to the old HTTP path.

Rough estimate: 3–5 person-days in total for a single-call prototype. Word-level tracking of what was heard and barge-in handling are planned in thinking_tools_bargein_plan.md; concurrent inference for several calls and moving to another engine are estimated separately.
