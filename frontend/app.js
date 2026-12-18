// Voice-agent client: microphone -> backend WebSocket (16 kHz PCM16), agent audio <- backend (24 kHz PCM16).
"use strict";

const $ = (id) => document.getElementById(id);
const call = { muted: false, ws: null, micCtx: null, playerCtx: null, stream: null, capture: null, player: null, ready: false, playbackPaused: false, wakeAbort: null, hangingUp: false };
const replies = new Map();
let youTurn = null;

// Call phases: the header badge, the orb colour and the orb label all follow these.
const PHASE_LABELS = {
  idle: "idle", waking: "waking services…", connecting: "connecting", listening: "listening",
  you: "you are speaking", thinking: "agent is thinking", agent: "agent is speaking", stopping: "stopping containers…",
};
function setState(phase) {
  call.phase = phase;
  $("state").textContent = PHASE_LABELS[phase];
  Orb.setPhase(phase);
  setDock(phase);
}

// ---------------------------------------------------------------- call dock (phone-style controls)
const DOCK_MODE = { idle: "idle", waking: "calling", connecting: "calling", listening: "active", you: "active", thinking: "active", agent: "active", stopping: "ending" };
const DOCK_TEXT = { idle: "Ready to call", waking: "Calling… waking the AI services", connecting: "Connecting…", stopping: "Ending call…" };
const dock = { timer: null, startedAt: 0 };

function setDock(phase) {
  const mode = DOCK_MODE[phase];
  $("callbar").dataset.call = mode;
  $("connectWrap").hidden = mode !== "idle";
  $("hangupWrap").hidden = mode === "idle";
  $("muteWrap").hidden = mode === "idle";
  $("mute").disabled = mode !== "active";
  $("hangupLabel").textContent = mode === "calling" ? "Cancel" : mode === "ending" ? "Ending…" : "End";
  $("callStatus").textContent = DOCK_TEXT[phase] ?? PHASE_LABELS[phase];
  if (mode === "active") {
    if (!dock.timer) {
      dock.startedAt = Date.now();
      dock.timer = setInterval(tickTimer, 1000);
    }
    tickTimer();
  } else if (dock.timer && mode !== "calling") {
    stopTimer();
  }
  $("callTimer").hidden = mode !== "active";
  // The start-up panel stays up while services wake, and after a failure until it is dismissed.
  if (phase === "connecting" && boot.real && !boot.error) $("bootTitle").textContent = "All services ready, connecting…";
  $("boot").hidden = !(phase === "waking" || (phase === "connecting" && boot.real) || boot.fakeHold || boot.error);
}
function tickTimer() {
  const s = Math.floor((Date.now() - dock.startedAt) / 1000);
  $("callTimer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
function stopTimer() { clearInterval(dock.timer); dock.timer = null; }

function setMuted(muted) {
  call.muted = muted;
  SceneView.mute(muted);
  call.stream?.getAudioTracks().forEach((track) => { track.enabled = !muted; });
  $("mute").setAttribute("aria-pressed", String(muted));
  $("mute").setAttribute("aria-label", muted ? "Unmute microphone" : "Mute microphone");
  $("muteLabel").textContent = muted ? "Unmute" : "Mute";
}
$("mute").onclick = () => setMuted(!call.muted);

// ---------------------------------------------------------------- start-up panel (which services are ready)
const boot = { error: null, real: false, fakeHold: false, fakeTimer: null };
const BOOT_NAMES = ["atd", "thinker", "tts"];

function bootRow(name, status, text) {
  const row = $(`boot-${name}`);
  row.className = status;
  row.querySelector(".dot").className = `dot ${status}`;
  row.querySelector(".boot-text").textContent = text;
  const ready = BOOT_NAMES.filter((n) => $(`boot-${n}`).classList.contains("ok")).length;
  $("bootSummary").textContent = `${ready} of ${BOOT_NAMES.length} ready`;
}
function resetBoot() {
  clearTimeout(boot.fakeTimer);
  boot.fakeTimer = null;
  boot.fakeHold = false;
  boot.error = null;
  boot.real = false;
  $("bootTitle").textContent = "Starting the call…";
  $("bootError").hidden = true;
  $("bootDismiss").hidden = true;
  for (const name of BOOT_NAMES) bootRow(name, "", "–");
}
function showBootError(message) {
  boot.error = message;
  $("bootTitle").textContent = "Couldn't start the call";
  $("bootError").textContent = message;
  $("bootError").hidden = false;
  $("bootDismiss").hidden = false;
  $("boot").hidden = false;
}
$("bootDismiss").onclick = () => { boot.error = null; $("boot").hidden = true; };

function logLine(text, cls) {
  const line = document.createElement("div");
  if (cls) line.className = cls;
  line.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  $("log").prepend(line);
}

function service(name, status, text) {
  $(`dot-${name}`).className = `dot ${status}`;
  $(`svc-${name}`).textContent = text;
}

function addTurn(kind, label) {
  $("transcript").querySelector(".transcript-empty")?.remove();
  const el = document.createElement("div");
  el.className = `turn ${kind}`;
  el.innerHTML = `<div class="who"></div><div class="body"></div>`;
  el.querySelector(".who").textContent = label;
  $("transcript").append(el);
  $("transcript").scrollTop = $("transcript").scrollHeight;
  return el;
}

function level(el, rms) { el.style.width = `${Math.min(100, Math.sqrt(rms) * 220)}%`; }

// One animation frame loop while a call is up: the mic level comes from the capture worklet,
// the agent level from an analyser on what is actually being played (so it follows pauses and barge-in).
const meter = { raf: 0, mic: 0, buf: null };
function meterTick() {
  meter.raf = 0;
  if (!call.player) return;
  let agent = 0;
  if (call.analyser) {
    call.analyser.getFloatTimeDomainData(meter.buf);
    let sum = 0;
    for (const v of meter.buf) sum += v * v;
    agent = Math.sqrt(sum / meter.buf.length);
  }
  meter.mic *= 0.85; // the capture worklet only reports every few tens of ms; let the bar fall in between
  level($("micLevel"), meter.mic);
  level($("agentLevel"), agent);
  Orb.levels.mic = Math.min(1, Math.sqrt(meter.mic) * 2.2);
  Orb.levels.agent = Math.min(1, Math.sqrt(agent) * 2.2);
  meter.raf = requestAnimationFrame(meterTick);
}
function stopMeter() {
  if (meter.raf) cancelAnimationFrame(meter.raf);
  meter.raf = 0;
  meter.mic = 0;
  Orb.levels.mic = Orb.levels.agent = 0;
  level($("micLevel"), 0);
  level($("agentLevel"), 0);
}

// Keep the phone screen on during a call (best effort; not every browser has it).
async function holdScreen() {
  try { call.wakeLock = await navigator.wakeLock?.request("screen"); } catch { /* denied or unsupported */ }
}
function releaseScreen() {
  call.wakeLock?.release().catch(() => {});
  call.wakeLock = null;
}

async function loadConfig() {
  const config = await (await fetch("/api/config")).json();
  const voices = config.voices || [];
  const voiceSelect = $("voice");
  voiceSelect.replaceChildren(...voices.map(voice => new Option(`${voice.name} · ${voice.language}`, voice.name)));
  const savedVoice = localStorage.getItem("ttsVoice") || config.voice;
  const selected = voices.find(voice => voice.name.toLowerCase() === savedVoice?.toLowerCase())
    || voices.find(voice => voice.name === config.voice) || voices[0];
  if (selected) voiceSelect.value = selected.name;
  voiceSelect.disabled = !selected;
  for (const el of document.querySelectorAll("[data-model]")) {
    const name = el.dataset.model;
    el.textContent = config.fake && ["atd", "thinker", "tts", "stt"].includes(name)
      ? "Local fake" : config.scene_models?.[name] || "";
  }
  $("mode").textContent = config.fake ? "FAKE services (no Modal)" : "Modal services";
  $("mode").className = `badge ${config.fake ? "fake" : "real"}`;
  $("costNote").textContent = config.fake
    ? "Local fakes: tones instead of speech, loudness instead of turn detection."
    : "Start call wakes the Modal services. Hang up stops their containers immediately.";
  return config;
}

$("voice").onchange = () => {
  const voice = $("voice").value;
  localStorage.setItem("ttsVoice", voice);
  if (call.ws?.readyState === WebSocket.OPEN) call.ws.send(JSON.stringify({ type: "voice", voice }));
};

// Each service is woken and shown on its own, so a slow cold start (Thinker, or a snapshot build) does not hide the others.
// Resolves to the names of the services that did not become ready (empty when all three answered).
async function wake() {
  if (call.wakeAbort) call.wakeAbort.abort();
  call.wakeAbort = new AbortController();
  const { signal } = call.wakeAbort;
  const names = ["atd", "thinker", "tts"];
  const ok = await Promise.all(names.map((name) => wakeOne(name, signal)));
  return names.filter((_, i) => !ok[i]);
}

async function wakeOne(name, signal) {
  const t0 = performance.now();
  const show = (status, text, bootText = text) => { service(name, status, text); bootRow(name, status, bootText); };
  const timer = setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    show("wait", `starting… ${s} s`, `starting… ${s} s`);
  }, 1000);
  show("wait", "starting… 0 s");
  try {
    const result = await (await fetch(`/api/wake/${name}`, { method: "POST", signal })).json();
    if (!result.ok) throw new Error(result.error);
    show("ok", `ready (answered after ${result.seconds[name]} s)`, `ready · ${result.seconds[name]} s`);
    return true;
  } catch (err) {
    if (err.name === "AbortError") {
      show("", "–");
      return false;
    }
    show("bad", "not reachable");
    logLine(`${name} wake failed: ${err.message}`, "error");
    return false;
  } finally {
    clearInterval(timer);
  }
}

// Phones only start an AudioContext inside a tap, so this runs first in the click handler, before any await.
function createContexts() {
  call.micCtx = new AudioContext({ sampleRate: 16000 });
  call.playerCtx = new AudioContext({ sampleRate: 24000 });
  call.micCtx.resume().catch(() => {});
  call.playerCtx.resume().catch(() => {});
}

async function startAudio() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("the microphone needs a secure page: open this app over https:// (or localhost)");
  }
  await call.micCtx.audioWorklet.addModule("/static/capture-worklet.js");
  await call.playerCtx.audioWorklet.addModule("/static/player-worklet.js");
  call.stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  setMuted(call.muted); // a mute chosen before the stream existed still applies
  const source = call.micCtx.createMediaStreamSource(call.stream);
  call.capture = new AudioWorkletNode(call.micCtx, "capture");
  const mute = call.micCtx.createGain();
  mute.gain.value = 0;
  source.connect(call.capture).connect(mute).connect(call.micCtx.destination);
  call.capture.port.onmessage = (event) => {
    meter.mic = Math.max(meter.mic, event.data.rms);
    if (call.ready && call.ws && call.ws.readyState === WebSocket.OPEN) call.ws.send(event.data.pcm);
  };
  call.player = new AudioWorkletNode(call.playerCtx, "player", { outputChannelCount: [1] });
  call.player.connect(call.playerCtx.destination);
  call.analyser = call.playerCtx.createAnalyser();
  call.analyser.fftSize = 1024;
  meter.buf = new Float32Array(call.analyser.fftSize);
  call.player.connect(call.analyser);
  if (!meter.raf) meter.raf = requestAnimationFrame(meterTick);
  call.player.port.onmessage = (event) => {
    const msg = event.data;
    if (msg.type !== "played" && msg.type !== "paused") return;
    if (msg.type === "played") {
      call.playing = msg.playing;
      SceneView.playback(msg.playing);
      if (!msg.playing) settleAfterReply();
    }
    if (call.ws && call.ws.readyState === WebSocket.OPEN) {
      call.ws.send(JSON.stringify({ type: msg.type, id: msg.id, samples: msg.samples }));
    }
  };
}

function playAgent(buffer) {
  const pcm = new Int16Array(buffer);
  const samples = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
  call.player.port.postMessage({ type: "push", samples }, [samples.buffer]);
}

// The agent counts as speaking until the last of its audio has played, not until the backend finished
// generating it (speech is generated faster than it is played, so the two can be many seconds apart).
function settleAfterReply() {
  if (!call.replyDone || call.playing || call.playbackPaused || !call.ready) return;
  if (call.phase === "agent" || call.phase === "thinking") setState("listening");
}

function stopWaiting(reply) {
  if (!reply.timer) return;
  clearInterval(reply.timer);
  reply.timer = null;
  reply.waiting.remove();
}

function onEvent(ev) {
  SceneView.event(ev);
  switch (ev.type) {
    case "ready":
      call.ready = true;
      call.playbackPaused = false;
      setState("listening");
      logLine("call started");
      break;
    case "tick":
    case "tts_mark":
      break;
    case "prompt":
      prompt.applied = prompt.sent;
      logLine(`system prompt applied (${ev.chars} characters with the output rules)`);
      markPrompt();
      break;
    case "voice":
      logLine(`voice set to ${ev.voice} for the next reply`);
      break;
    case "turn":
      logLine(`${ev.event}${ev.how ? ` (${ev.how})` : ""}${ev.trigger ? ` (${ev.trigger})` : ""} @ ${ev.end_ms} ms`);
      if (ev.event === "turn_start") {
        Orb.setCaption("");
        if (!youTurn) youTurn = addTurn("you", "You");
        youTurn.querySelector(".body").textContent = "speaking…";
        setState("you");
      } else if (ev.event === "turn_end") {
        setState("thinking");
      }
      break;
    case "reply_start": {
      if (youTurn) youTurn.querySelector(".body").textContent = `${ev.caller_audio_s} s of audio sent to the Thinker`;
      const lastYouTurn = youTurn;
      youTurn = null;
      Orb.setCaption("");
      call.replyDone = false;
      const el = addTurn("agent", `Agent · reply ${ev.reply}`);
      const waiting = document.createElement("div");
      waiting.className = "metrics";
      el.append(waiting);
      const t0 = performance.now();
      const tick = () => { waiting.textContent = `waiting for the Thinker… ${Math.round((performance.now() - t0) / 1000)} s`; };
      tick();
      replies.set(ev.reply, { el, waiting, timer: setInterval(tick, 1000), you: lastYouTurn });
      break;
    }
    case "segment":
      if (!call.playbackPaused) setState("agent");
      break;
    case "transcript": {
      const reply = replies.get(ev.reply);
      if (!reply || reply.interrupted) break;
      stopWaiting(reply);
      if (!reply.text) {
        const body = reply.el.querySelector(".body");
        if (ev.emotion && ev.emotion !== "neutral") {
          const emotion = document.createElement("span");
          emotion.className = "emo";
          emotion.textContent = ev.emotion;
          body.append(emotion);
        }
        reply.text = document.createElement("span");
        body.append(reply.text);
      }
      reply.text.textContent = ev.text;
      Orb.setCaption(ev.text);
      $("transcript").scrollTop = $("transcript").scrollHeight;
      break;
    }
    case "caller_text": {
      // Whisper transcript of the caller turn, arriving after the reply was synthesized.
      if (!ev.text) break;
      const you = replies.get(ev.reply)?.you;
      if (you) you.querySelector(".body").textContent = ev.text;
      logLine(`you (reply ${ev.reply}): ${ev.text}`);
      break;
    }
    case "pause":
    case "resume":
    case "flush":
      call.playbackPaused = ev.type === "pause";
      if (call.player) call.player.port.postMessage(ev);
      if (ev.type === "resume") {
        if (youTurn) youTurn.remove();
        youTurn = null;
        setState("agent");
        logLine(`agent resumed after ${ev.paused_ms} ms`);
      }
      break;
    case "barge_in": {
      logLine("barge-in: agent stopped");
      const reply = replies.get(ev.reply);
      if (reply) {
        reply.interrupted = true;
        const text = reply.text?.textContent.trimEnd();
        if (text && !/[.!?…。！？]["'”’）)\]」』】]*$/u.test(text)) {
          reply.text.textContent = text + "...";
        }
        const note = document.createElement("div");
        note.className = "metrics";
        note.textContent = `interrupted — the caller heard: ${ev.heard || "(nothing)"}`;
        reply.el.append(note);
      }
      break;
    }
    case "metrics": {
      const reply = replies.get(ev.reply);
      if (!reply) break;
      stopWaiting(reply);
      const parts = [];
      if (ev.first_text_ms !== undefined) parts.push(`first text ${ev.first_text_ms} ms`);
      if (ev.first_audio_ms !== undefined) parts.push(`first audio ${ev.first_audio_ms} ms`);
      if (ev.tool_answer_first_audio_ms !== undefined) parts.push(`research answer ${ev.tool_answer_first_audio_ms} ms`);
      parts.push(`done ${ev.total_ms} ms`, `agent audio ${ev.agent_audio_s} s`);
      if (ev.usage) parts.push(`tokens ${ev.usage.prompt_tokens}+${ev.usage.completion_tokens}`);
      if (ev.thinking_ms !== undefined) parts.push(`thinking ${ev.thinking_ms} ms`);
      if (ev.thinking_usage) parts.push(`thinking pass tokens ${ev.thinking_usage.prompt_tokens}+${ev.thinking_usage.completion_tokens}`);
      const line = document.createElement("div");
      line.className = "metrics";
      line.textContent = `after turn end: ${parts.join(" · ")}`;
      reply.el.append(line);
      call.replyDone = true; // the reply is fully generated, but its audio may still be playing
      settleAfterReply();
      break;
    }
    case "sources": {
      const reply = replies.get(ev.reply);
      if (!reply) break;
      const sources = document.createElement("ul");
      for (const item of ev.items) {
        let url;
        try {
          url = new URL(item.url);
        } catch {
          continue;
        }
        if (!["http:", "https:"].includes(url.protocol)) continue;
        const link = document.createElement("a");
        link.href = url.href;
        link.textContent = item.title || url.hostname;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        const row = document.createElement("li");
        row.append(link);
        sources.append(row);
      }
      if (sources.childElementCount) reply.el.append(sources);
      break;
    }
    case "thinking_playback": {
      const reply = replies.get(ev.reply);
      if (!reply) break;
      const line = document.createElement("div");
      line.className = "metrics";
      line.textContent = `preamble played at ${ev.preamble_playback_ms} ms · answer at ${ev.answer_playback_ms} ms · gap ${ev.answer_gap_ms} ms`;
      reply.el.append(line);
      break;
    }
    case "error": {
      logLine(`error (${ev.where}): ${ev.message}`, "error");
      const el = addTurn("agent", "Error");
      el.querySelector(".body").textContent = ev.message;
      el.querySelector(".body").className = "body error";
      break;
    }
    case "activity": {
      // Until the activity view exists, show only tool and research steps, one line each.
      if (!["tool", "plan", "search", "brief", "select_articles", "fetch_article", "assess_evidence"].includes(ev.kind)) break;
      if (!["start", "end", "error", "fallback", "retry"].includes(ev.phase)) break;
      const took = ev.elapsed_ms !== undefined ? ` (${ev.elapsed_ms} ms)` : "";
      const detail = ev.detail ? ` ${JSON.stringify(ev.detail)}` : "";
      logLine(`reply ${ev.reply ?? "-"} · ${ev.kind} ${ev.phase}${took}${detail}`, ev.phase === "error" ? "error" : undefined);
      break;
    }
    default:
      logLine(JSON.stringify(ev));
  }
}

// ---------------------------------------------------------------- system prompt
// The persona text is the editable part of the system prompt; the backend appends the output rules.
const prompt = { presets: [], applied: null, sent: null };

function currentPreset() { return prompt.presets.find((p) => p.id === $("preset").value); }

function markPrompt() {
  const text = $("persona").value.trim();
  const dirty = prompt.applied !== null && text !== prompt.applied;
  const preset = currentPreset();
  const edited = preset && text !== preset.persona.trim();
  $("promptStatus").className = `note${dirty ? " dirty" : ""}`;
  $("promptStatus").textContent = [
    edited ? "edited" : "",
    dirty ? "not applied yet" : (prompt.applied !== null ? "applied to this call" : "used when the call starts"),
  ].filter(Boolean).join(" · ");
}

function savePrompt() {
  localStorage.setItem("promptPreset", $("preset").value);
  localStorage.setItem(`promptText:${$("preset").value}`, $("persona").value);
}

function sendPrompt() {
  savePrompt();
  if (call.ws && call.ws.readyState === WebSocket.OPEN) {
    prompt.sent = $("persona").value.trim();
    call.ws.send(JSON.stringify({ type: "prompt", persona: prompt.sent }));
  }
  markPrompt();
}

async function loadPrompts() {
  const data = await (await fetch("/api/prompts")).json();
  prompt.presets = data.presets;
  $("persona").maxLength = data.max_chars;
  $("outputRules").textContent = data.output_rules;
  $("preset").innerHTML = "";
  for (const p of data.presets) $("preset").append(new Option(p.name, p.id));
  const saved = localStorage.getItem("promptPreset");
  if (saved && data.presets.some((p) => p.id === saved)) $("preset").value = saved;
  showPreset();
}

function showPreset() {
  const preset = currentPreset();
  if (!preset) return;
  $("persona").value = localStorage.getItem(`promptText:${preset.id}`) ?? preset.persona;
  markPrompt();
}

$("preset").onchange = () => { localStorage.setItem("promptPreset", $("preset").value); showPreset(); };
$("persona").oninput = () => { savePrompt(); markPrompt(); };
$("applyPrompt").onclick = sendPrompt;
$("resetPrompt").onclick = () => {
  const preset = currentPreset();
  if (!preset) return;
  $("persona").value = preset.persona;
  localStorage.removeItem(`promptText:${preset.id}`);
  markPrompt();
};

function resetTranscriptState() {
  for (const reply of replies.values()) stopWaiting(reply);
  replies.clear();
  youTurn = null;
}

async function connect() {
  $("connect").disabled = true;
  createContexts(); // first, inside the tap
  resetBoot();
  holdScreen();
  resetTranscriptState();
  $("transcript").replaceChildren();
  const empty = document.createElement("div");
  empty.className = "transcript-empty";
  empty.textContent = "Waiting for the conversation to begin.";
  $("transcript").append(empty);
  Orb.setCaption("");
  SceneView.clear();
  try {
    const config = await loadConfig();
    if (config.fake) {
      boot.fakeHold = true;
      setDock(call.phase || "idle");
      for (const name of ["atd", "thinker", "tts"]) {
        service(name, "ok", "fake");
        bootRow(name, "ok", "fake");
      }
      boot.fakeTimer = setTimeout(() => {
        boot.fakeTimer = null;
        boot.fakeHold = false;
        setDock(call.phase || "idle");
      }, 5000);
    }
    else {
      // The microphone and the call start only once all three services answer.
      setState("waking");
      boot.real = true;
      $("hangup").disabled = false; // lets the caller give up while waiting
      const attempt = call.attempt = (call.attempt || 0) + 1;
      const failed = await wake();
      if (attempt !== call.attempt || call.hangingUp || !call.wakeAbort) return; // hung up meanwhile
      if (failed.length) throw new Error(`not ready: ${failed.join(", ")}`);
      logLine("all services ready, starting the call");
    }
    await startAudio();
    setState("connecting");
    const url = new URL(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    const initialVoice = $("voice").value;
    if (initialVoice) url.searchParams.set("voice", initialVoice);
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    call.ws = ws;
    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) playAgent(event.data);
      else onEvent(JSON.parse(event.data));
    };
    ws.onopen = () => {
      sendPrompt();
      const voice = $("voice").value;
      if (voice && voice !== initialVoice) ws.send(JSON.stringify({ type: "voice", voice }));
    };
    ws.onclose = () => { logLine("call ended"); hangup(); };
    ws.onerror = () => logLine("WebSocket error", "error");
    $("hangup").disabled = false;
  } catch (err) {
    logLine(`cannot start: ${err.message}`, "error");
    showBootError(err.message);
    await hangup();
  }
}

async function hangup() {
  if (call.hangingUp) return;
  call.hangingUp = true;
  clearTimeout(boot.fakeTimer);
  boot.fakeTimer = null;
  boot.fakeHold = false;
  $("hangup").disabled = true;
  call.ready = false;
  SceneView.end();
  call.attempt = (call.attempt || 0) + 1;
  if (call.wakeAbort) { call.wakeAbort.abort(); call.wakeAbort = null; }
  if (call.ws) { const ws = call.ws; call.ws = null; ws.onclose = null; ws.close(); }
  prompt.applied = null;
  markPrompt();
  resetTranscriptState();
  if (call.stream) call.stream.getTracks().forEach((t) => t.stop());
  for (const ctx of [call.micCtx, call.playerCtx]) if (ctx) await ctx.close().catch(() => {});
  Object.assign(call, { playing: false, replyDone: false, micCtx: null, playerCtx: null, stream: null, capture: null, player: null, analyser: null });
  stopMeter();
  setMuted(false);
  releaseScreen();
  Orb.setCaption("");
  setState("stopping");
  try {
    const res = await (await fetch("/api/hangup", { method: "POST" })).json();
    if (!res.ok) throw new Error(res.error || "failed to stop containers");
    if (!res.fake) {
      for (const name of ["atd", "thinker", "tts"]) service(name, "", "–");
      const count = Array.isArray(res.stopped) ? res.stopped.length : 0;
      if (res.skipped) {
        logLine(`containers left running: still starting (${res.not_ready.join(", ")}), `
          + "so their snapshots are not cut off; Modal stops them after 5 min idle");
      } else {
        logLine(`stopped ${count} Modal container(s)`);
      }
    }
  } catch (err) {
    logLine(`hangup container stop failed: ${err.message}`, "error");
  } finally {
    call.hangingUp = false;
    setState("idle");
    $("connect").disabled = false;
    $("hangup").disabled = true;
  }
}

$("connect").onclick = connect;
$("hangup").onclick = hangup;
function startApp() {
  $("lock").hidden = true;
  loadConfig().catch(() => {});
  loadPrompts().catch((err) => logLine(`cannot load prompts: ${err.message}`, "error"));
}

// The page and its scripts are public so the orb shows behind the password prompt; the API needs the login cookie.
$("lockForm").onsubmit = async (event) => {
  event.preventDefault();
  const error = $("lockError");
  error.hidden = true;
  try {
    const res = await fetch("/login", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: $("lockPassword").value }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    startApp();
  } catch (err) {
    error.textContent = err.message;
    error.hidden = false;
    $("lockPassword").select();
  }
};
fetch("/api/auth").then((res) => res.json()).catch(() => ({ required: false })).then((auth) => {
  if (!auth.required || auth.authenticated) startApp();
  else $("lockPassword").focus();
});
