# Design: switching thinking per reply, tool calls, progress updates, resumable barge-in and eager drafts

2026-12-17. Covers the call agent's reply handling ([backend/session.py](../backend/session.py)), the Thinker server (sglang-omni and its patch) and browser playback. Prompt presets and local playback and interruption handling are implemented. The next phase is request-level thinking and two-pass replies.

## Goals

- Keep simple replies as fast as they are now, and use the Thinker's thinking mode (`<think>`) only for questions that need it.
- Before thinking or calling a tool, say a short preamble such as "let me think about that" or "let me look that up".
- When a tool or a background LLM call takes long, say what is actually happening as it progresses.
- Do not rebuild a reply from scratch after a false barge-in. If it was a false alarm, continue where the agent stopped.
- Know which words the caller has actually heard, even with live TTS and when interrupted mid-generation.
- Hold up under barge-ins in a row and in every reply stage.
- Start drafting the reply at ATD's early end-of-turn signal (`eager`), without speaking or acting on it until the turn is confirmed.

## Current state (2026-12-17)

| Item | State | Source |
| --- | --- | --- |
| Thinking mode | Off for the whole server | `factory.enable_thinking: false` in sglang-omni `examples/fish_realtime/thinker.yaml` |
| Switching thinking per request | Not possible | The request model `Completion` is `extra="forbid"`; its only fields are `model`, `messages`, `stream`, `max_tokens` (at most 2048) and `temperature` |
| Thinking switch | Added, off by default | `THINKER_ENABLE_THINKING` in [modal/modal_app.py](../modal/modal_app.py). When on, `--thinker.factory.enable_thinking true` is added at launch. This launch option is untested |
| Thinking limit | No separate limit | Thinking and the reply share one `max_tokens` |
| Tool calls | Contents are dropped | The streaming patch (`SpeakableTextStream`) speaks up to a marker such as `<tool` and stops there |
| Barge-in | Stops at once | On `turn_start`, the Thinker generation and TTS are stopped and queued audio is dropped (`_barge_in`) |
| Prompt | Presets done | [backend/prompts.py](../backend/prompts.py). The persona can be switched and edited in the frontend; the backend always appends the output rules |
| What the caller heard (live TTS) | Coarse, and lost on a mid-generation barge-in | `_live_reply` records the whole reply as one `Spoken` segment, and only after TTS sends `done`. A barge-in before that leaves `reply.spoken` empty, so the history says the caller heard nothing. After it, `_heard` estimates words by the time ratio across the whole reply |
| Early end-of-turn (`eager`) | Ignored | ATD sends an `eager` event shortly before `turn_end` (the fake ATD imitates it); `_on_turn_event` handles only `turn_start` and `turn_end` |
| Repeated barge-ins | Few tests | The tests cover one barge-in that keeps only what was heard, not barge-ins in a row or in each reply stage |

The Thinker hears audio with no transcription. Only the Thinker can tell what the caller said, so a light keyword-based check is not possible.

## Overall flow

```
caller eager
  └─ draft of pass 1 (held, not spoken; dropped if the caller keeps talking)
caller turn_end
  └─ Pass 1 (or the confirmed draft): Thinker, thinking off (as fast as now)
       ├─ ordinary reply ............................ spoken as is (as now)
       ├─ [think] preamble .......................... speak the preamble + pass 2: Thinker, thinking on → answer
       └─ preamble <tool_call>…</tool_call> ......... speak the preamble + run the tool (managed as a call-wide job)
                                                       ├─ progress → spoken updates (Haiku 5.5, with fixed lines as fallback)
                                                       └─ result → back to the Thinker, which writes the answer
caller turn_start (while the agent is speaking)
  └─ pause → on turn_end, decide "false alarm" or "real barge-in" → resume / commit
```

## 1. Switching thinking per request (server patch)

Extend the patch already applied, `modal/patches/sglang-omni-fish-thinker-streaming.patch`.

- Add an optional field `enable_thinking: bool | None` to `Completion`. When it is missing, use the server default.
- Pass the request's value to the frontend's `apply_chat_template(..., enable_thinking=...)`. The check that the template ends with `</think>` when thinking is off must also use the request's value.
- The engine's cut at `</think>` and `SpeakableTextStream(…, enable_thinking)` also use the request's value.
- The server stays a single instance. The pinned checkpoint inserts an empty, closed thinking block when off and an open thinking block when on. Earlier assistant turns omit past reasoning. The pinned server configuration disables the radix cache and allows one running request, so measure actual first-audio latency and check whether an interruption decision waits behind pass 2 before changing either setting.
- With thinking on, add the thinking to `max_tokens` (about 1000–2000; the model's limit is 2048).
- To check: what the checkpoint's chat template inserts when thinking is off (an empty `<think></think>`?), and how the template treats earlier assistant turns.

## 2. Deciding whether to think (two passes with `[think]`)

The Thinker itself decides in pass 1. There is no separate classification call.

1. The pass-1 (thinking off) prompt says: "If the question needs careful reasoning, write `[think]` followed by one short preamble sentence and stop. Otherwise answer normally."
2. The backend checks whether the reply starts with `[think]`, before parsing the emotion tag.
3. On `[think]`:
   - Speak the preamble with TTS. The model writes it to fit the context, for example "Good question, let me work that out."
   - Start pass 2 (thinking on) at the same time, with the same messages as pass 1. Append to the system prompt: "You have already told the caller '<preamble>'. Do not repeat it; start with the answer."
   - Play pass 2's answer right after the preamble finishes, using the existing audio timeline.
4. The assistant text kept in the history is "preamble + answer", limited to what the caller actually heard.

Changes needed:
- Add the `[think]` exception to the pass-1 prompt. The reply router consumes the marker before sending text to `SegmentBuilder` or TTS.
- `Reply` gets a stage (`routing` / `thinking` / `answering`). A pause holds playback while the reply keeps running. An interruption that commits cancels all generation and synthesis owned by the old reply.

Metrics to add: `routed_to_think`, `preamble_first_audio_ms`, `thinking_ms` (pass 2 start to first text) and `answer_first_audio_ms`. These show how much of the wait the preamble audio (1–2 s) hides.

Rejected alternatives:
- Thinking always on: even simple replies get slower.
- Thinking on, with the preamble spoken first: the template starts the reply with `<think>`, so there is no way to speak before thinking.

## 3. Tool calls

- **Server**: each request carries the backend's available `tools` definitions. The pinned checkpoint uses them in its native chat template. The response streams speakable text ahead of the marker and returns the completed Fish tool block in the separate `fish_tool_call` field.
- **Preamble**: the prompt says "Before calling a tool, say in one sentence what you are about to do." The current patch already speaks the text before the marker, so one call is enough for the preamble.
- **Running tools**: register each tool's name, description, JSON Schema and handler in the backend. The registry verifies the name and arguments before execution. Submit the call and its result to the Thinker using the checkpoint's `tool` message format. The first version allows one tool execution per reply. A future multi-call loop can be managed in the backend using the same request and response fields.
- **Ownership**: a running tool belongs to the call, not to a reply. `Session` holds it as a `Job`. A barge-in does not stop it (section 6).

```
Job: id, kind(tool / llm), args, started_at, state(running / done / failed / cancelled),
     progress_events[], result, spoken_updates[]
```

### First tool: web search

- Expose `web_search` with one argument, `query`, a short search phrase. The Thinker uses it when the caller asks to look something up or when the answer depends on current information. For example, the caller asks whether a new Python version has shipped, the Thinker says it will check, and the backend runs the search after the caller's turn is confirmed.
- Implement one search request per tool call through the backend's existing `aiohttp` client. [Brave Web Search](https://api-dashboard.search.brave.com/documentation/services/web-search) is the initial provider candidate. Read the API key from backend configuration and send only the query to the provider. Advertise `web_search` to the Thinker when search is configured.
- Validate the tool name and query before creating the job. Return up to five results with a title, URL and short snippet, within a fixed text budget. Pass snippets to the Thinker as external source material. The Thinker writes a short spoken answer grounded in those results. Show the sources in the browser with clickable titles and have the spoken answer name relevant sources when useful.
- Report `started`, `done` or `failed` from the actual request. Handle no results and provider errors or timeouts with a short spoken status. A search that finishes during an interruption delivers its result through the call-wide job rules in section 6.
- In D, use a fake search provider to test a grounded answer, no results, timeout and interruption during search. With the provider configured and the patched Thinker available, run one end-to-end call to check the preamble, answer and source links. In F, verify that discarded eager drafts make zero search requests.

## 4. Progress updates (Claude Haiku 5.5)

### Division of work

| Who | Role |
| --- | --- |
| Tool runner | Reports progress: `started`, `step` (for example "3 search results"), `partial`, `done`, `failed`. A background LLM is read as a stream so its stages are known |
| Backend (scheduler) | Decides when to speak: keeps a gap between updates, respects a maximum count, and stops updates when the answer arrives |
| Haiku 5.5 | Only turns the given facts into one spoken sentence |
| Fixed lines | The first line, and the fallback when Haiku does not answer in time |

Why not the Thinker: every Thinker call re-reads the audio history, which is heavy, and its context is only 8192 tokens. Tool progress is text, so no audio understanding is needed.

### Rules

- **Facts only**: "I've got the results" may be said only after `done` or `partial` has arrived. Haiku receives only the facts that arrived and chooses only the wording.
- **Timing**: about 1.5 s before the preamble finishes playing (judged from the playback position the browser reports), start preparing the next update if the job is still running, so no silence opens up.
- **Spacing**: at least 4–6 s between updates, and at most 3–4 updates per job.
- **Stopping**: if the result is about to arrive (within about 0.5 s), drop the update being prepared. When the answer arrives, end the update being spoken at a sentence boundary.
- **History**: updates the caller heard go into the history as assistant text, so the Thinker can connect to them ("as I said, I looked it up") and does not repeat them.

### Calling Haiku 5.5

- Use the official Python SDK (`AsyncAnthropic` from `anthropic`), model ID `claude-haiku-5-5`.
- Settings for speed:
  - `output_config={"effort": "low"}`
  - `thinking={"type": "disabled"}` (Haiku 5.5 accepts it at effort high or below)
  - `max_tokens` around 100 (one sentence)
  - do not send `temperature` (a non-default value returns 400)
  - assistant prefill is not available
- Per-request timeout with `client.with_options(timeout=1.5, max_retries=0)`; on timeout, use a fixed line. The SDK retries twice by default, so turn that off or the wait grows.
- One sentence, so no streaming. If the first audio feels late, try streaming the reply into TTS.
- Input: the tool call the Thinker wrote (what it is trying to find out), the progress that arrived, the elapsed time and the updates already spoken. Output: one English sentence. The backend adds the emotion tag (`[calm]` or `[neutral]`).
- Authentication: locally `ant auth login` (or `ANTHROPIC_API_KEY`). Each call costs a few hundred tokens.

## 5. Tracking what the caller has heard (prerequisite for section 6)

Resuming (section 6) needs three things from this: the resume point ("back to the start of the word"), the history text ("what the caller heard") and the unspoken rest. With live TTS, one synthesis covers the whole reply, so the time ratio used today drifts badly, and a barge-in during generation records nothing at all.

### Design

- **Record during synthesis.** `_live_reply` keeps a running record of the input text, PCM and marks for the utterance. The browser acknowledges each pause with its exact render cursor. The reply keeps the furthest rendered position even when playback rewinds.
- **The TTS server reports alignment marks.** With each PCM chunk, the live TTS server sends `{"type": "mark", "text_chars": N, "audio_samples": M}`: how many characters of the input text had been consumed when the chunk's audio was generated. This is cheap, because the generation loop already knows which text step it is on.
- **Correct for the lead.** Text is consumed before it is pronounced, so the consumption position alone overstates what was said. Measure the lag offline: run Whisper word timestamps on the bench_out/live recordings and compare them with the marks. Subtract the measured lag, then round down to a word start.
- **Be conservative.** When in doubt, report fewer words as heard. Repeating a word on resume is better than skipping one, and a history that claims less is safer than one that claims words never spoken.
- **Map playback to text.** The backend already receives the browser's played position (`played_ms`). Find the last mark at or before it, apply the lag correction, and get the character offset that was heard. Resume, history and the unspoken rest all come from this one offset.
- **Display text as it plays.** Reveal complete words on the browser's playback reports. Keep the visible prefix during pauses and rewinds. When the voice provides no marks, estimate word timing for the display and keep the existing conservative history calculation.
- **Sentence-mode TTS** (the HTTP fallback) keeps per-segment timing; apply the same word rounding inside the segment that was cut.

### Done when

- On recorded calls, the heard offset is within one word of Whisper's word timestamps in at least 9 of 10 cuts, and never later than what was actually said.
- A barge-in during generation records the heard text (a test with the fakes).

## 6. Barge-in: pause first, then resume or commit

### Flow

1. **`turn_start` (pause)**
   - Send `pause` to the browser. The player stops playback but keeps its queue.
   - The server keeps the Thinker generation, TTS and jobs running. New audio is still sent and waits in the browser's queue.
   - To the caller, the agent goes quiet as fast as it does now.
2. **`turn_end` (decide)**
   - Let the Thinker decide from the caller audio, including brief turns such as "wait" or "no". It returns only `[resume]` for a backchannel. For a new turn, its response stream becomes the new answer once the backend commits the interruption.
   - Allow up to six seconds for the decision. A newer turn start cancels the pending decision and keeps the audio paused until the latest turn ends. Measure the decision latency on real calls before considering a duration shortcut.
3. **Resume**
   - If playback stopped mid-word, step back to the start of the word. If the pause was long (over about 2 s), restart the sentence.
   - The caller's audio does not go into the history.
4. **Commit**
   - `flush` the queue and stop generating the reply. Record the rendered prefix from the playback cursor and available word marks.
   - Keep the generated, unspoken text for 30 seconds. If the Thinker recognizes a later request to continue, synthesize the saved text directly.

### Jobs are not stopped by a barge-in

- A job stops only when the Thinker decides the caller said "never mind", on a timeout, or when the call ends.
- If a job finishes after a barge-in, report it at the next free moment: "By the way, I've finished looking that up."

### Alternative: duck instead of pause

- Lower the volume at once (for example to 30%), and pause if the caller keeps talking (about 0.3 s).
- Short backchannels then do not break the flow, but the voice stays quiet until the decision is made. Try both and choose.

### Changes needed

- Add `pause` / `resume` / `flush` and the step-back to the browser player (`player-worklet.js`).
- Add a reply state (`playing` / `paused` / `committed`) to `Session`, and split `_barge_in` into pause and commit.
- A barge-in during pass 2 (section 2) or a tool call (section 3) is handled by the same pause.

### Repeated barge-ins: tests that must pass before this is done

Pausing and resuming adds states, and each state can be interrupted again. Each row is a test against the fakes; checks are listed after the table.

| Case | Expected |
| --- | --- |
| Barge-in while paused (caller stops, then speaks again before the decision) | One pause continues; the decision waits for the last `turn_end` |
| Barge-in right after resuming | Pauses again; the resume point moves forward only by what was actually played |
| Two false alarms in a row | Resumes twice; no word is skipped or played twice beyond the step-back |
| Barge-in during the preamble (section 2) | Pass 2 keeps running while paused; on commit, both passes stop |
| Barge-in while waiting for pass 2's first text | Pause has nothing to stop playing; on resume, the answer plays as it arrives |
| Barge-in during a progress update (section 4) | The update is paused like any speech; on commit, the job keeps running |
| Barge-in while a `[resume]` check is running | The check is dropped and a new decision follows the latest turn |
| Barge-in after the reply is fully generated but still playing | Resume uses the buffered audio; nothing is regenerated |
| Commit, then the caller says "go on" | Continues from the kept unspoken rest, without a new Thinker call for the content |
| Barge-in during an eager draft (section 7) | The draft is dropped; nothing had been spoken |

Checks for every case: no audio plays after a commit; the history matches what was played (section 5); no request or job is left running that the state does not own; the metrics show the pause, the decision and how long it took.

## 7. Eager drafts

ATD sends `eager` shortly before it confirms `turn_end`. Starting pass 1 at `eager` instead of `turn_end` can take the gap between the two off every reply. This is a speed improvement, separate from the main line, and is built last. Its rules are fixed now because they constrain the reply states above.

### Rules

- **Only pass 1 runs as a draft.** Pass 2 (thinking), tool calls, jobs and Haiku updates start only after `turn_end` confirms the turn. A tool can have effects outside the call that cannot be undone.
- **Nothing is spoken from a draft.** Not even the preamble. The draft's text is held, and TTS starts only on `turn_end`.
- **Dropped when the caller keeps talking.** If a `turn_start` (or more caller speech) follows the `eager` without a `turn_end`, cancel the draft request and discard its text.
- **Confirmed only if the audio matches.** On `turn_end`, the draft is used only if the caller audio it was built from ends where the confirmed turn ends (within one ATD chunk). Otherwise discard it and start pass 1 normally.
- **One draft at a time.** A new `eager` cancels the previous draft.
- **The reply gets a `draft` state** before `routing`. A barge-in into the agent's own earlier reply during a draft follows section 6 as usual.

### Measure

- How often a draft is used, and how much it saves (`eager` time to `turn_end` time, and first audio with and without the draft).
- Wasted Thinker calls from dropped drafts, and whether they slow down the confirmed reply on the shared GPU.

## Implementation order

| Step | Work | Main files | Modal |
| --- | --- | --- | --- |
| A0 | Tracking what was heard (section 5) | session.py, tts_server.py / live_tts.py (marks), offline Whisper check | Deploy needed for the marks; the backend side and the fakes do not |
| A | Barge-in pause and resume, with the repeated barge-in tests (section 6) | session.py, app.js, player-worklet.js | Not needed |
| B | Thinking per request (section 1) | sglang-omni patch | Deploy needed |
| C | Two passes with `[think]` (section 2) | session.py, prompts.py, speech.py | Real-call check after B is deployed |
| D | Receiving tool calls and shipping `web_search` as the first tool (section 3) | Thinker patch, backend tool runner and config, session.py, app.js | Thinker patch needs deployment. The search request runs from the backend |
| E | Progress updates (section 4) | new module (jobs and scheduler), Haiku 5.5 | Not needed (uses the Haiku API) |
| F | Eager drafts (section 7) | session.py | Not needed |

- The local A0 and A implementation runs via `python -m backend.server --fake`. The fake Live TTS emits deterministic word-end marks. Run `python -m pytest` for the backend and `node --test frontend/tests/player-worklet.test.cjs` for pause, rewind and flush at the PCM level.
- With an unmarked Live TTS stream, resume from the stop cursor and record a completed utterance after it has fully played. The production TTS emits raw text-consumption marks when requested. Deploy the producer and calibrate those marks against real audio before using them as word boundaries.
- A, E and F can be built against the local fakes (`backend/fakes.py`). With a fake Thinker that returns `[think]`, `[resume]` and tool calls, fake jobs with delays and progress events, and the fake ATD's `eager` events, even the timing can be tested.
- Batch B/C, D's generic Thinker tool transport and A0's raw TTS marks into the same Modal deployment window. Once those interfaces are deployed, tool definitions, execution and provider changes live in the backend. Use paired PCM and marks from the real TTS to calibrate the text-consumption lead before those marks drive word-level playback and history.

### Next phase: request-level thinking and two-pass replies (B/C)

The backend, fake services and pinned Thinker patch can be exercised locally. Routing is on by default; `THINKER_TWO_PASS=0` turns it off. The real endpoint must run the updated patch.

1. **Patch the pinned Thinker source.** Trace native chat request parsing, template construction, generation and output filtering. Resolve `enable_thinking` once per request and carry it through each stage. An omitted value inherits the server default. Check the actual checkpoint template with previous assistant turns and compare omitted, `false` and `true` on the same instance, in streaming and non-streaming mode. Test overlapping requests with different values and a thinking run that runs out of tokens before `</think>`.
2. **Wire the backend against fakes.** Enable routing once the endpoint supports the request field. Keep pass 1 and interruption decisions explicitly thinking-off when using the patched server. Inspect the leading SSE text only until `[think]` is recognized or ruled out, then keep ordinary replies streaming through the current TTS path. Test split markers. On `[think]`, speak its short preamble and start pass 2 with thinking on. Give pass 2 the original context and the preamble already queued for speech. Queue the answer after the preamble on the same playback timeline. Keep usage and latency per request, and produce a short spoken fallback if pass 2 fails or yields no speakable text.
3. **Check interactions locally before deployment.** Verify that a simple reply makes one request, a routed reply makes two, the control marker and reasoning never reach the browser transcript or TTS, and the preamble and answer appear in playback order. Pause during the preamble and while waiting for pass 2, then exercise both resume and commit. A resume reuses the active requests and buffered audio. A commit cancels the old reply and uses the rendered prefix for history.
4. **Validate with one Modal deployment window.** Prepare the deployment diff and a warm baseline for simple calls. After deployment, exercise omitted/false/true directly against the same Thinker endpoint, then call through the browser with simple and reasoning prompts. Record routing choice, pass-2 time to first speakable text, and time from turn end to actual playback of the preamble and answer. Compare the silence between preamble and answer and the ordinary-call first-audio latency against the baseline. Include a follow-up turn and an interruption during thinking. Check the health of Thinker, TTS and ATD and stop the test containers when the test window ends.

## Open questions and measurements

- How much later the first audio arrives with thinking on (thinking token count and generation speed), and how much of it the preamble hides.
- Whether `--thinker.factory.enable_thinking true` is accepted at launch.
- The checkpoint's template: what it inserts with thinking off, how tool results are passed, and how earlier assistant turns are handled.
- The thresholds for barge-in decisions (0.5 s, 2 s, 30 s), and whether ATD's `p_speak` helps.
- Whether `[think]` is chosen at a good rate (too often is slow, too rarely gives shallow answers).
- Which feels more natural: pausing or ducking.
- The lag between text consumption and pronunciation in live TTS, and whether one fixed value is enough or it depends on speed and sentence position.
- How far ahead of `turn_end` the real ATD sends `eager`, and how often a turn continues after it.
