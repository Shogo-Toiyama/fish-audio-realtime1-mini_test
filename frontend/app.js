// Voice-agent client: microphone -> backend WebSocket (16 kHz PCM16), agent audio <- backend (24 kHz PCM16).
"use strict";

const $ = (id) => document.getElementById(id);
const call = { ws: null, micCtx: null, playerCtx: null, stream: null, capture: null, player: null, ready: false, playbackPaused: false, wakeAbort: null, hangingUp: false };
const replies = new Map();
let youTurn = null;

function setState(text) { $("state").textContent = text; }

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
  const el = document.createElement("div");
  el.className = `turn ${kind}`;
  el.innerHTML = `<div class="who"></div><div class="body"></div>`;
  el.querySelector(".who").textContent = label;
  $("transcript").append(el);
  $("transcript").scrollTop = $("transcript").scrollHeight;
  return el;
}

function level(el, rms) { el.style.width = `${Math.min(100, Math.sqrt(rms) * 220)}%`; }

async function loadConfig() {
  const config = await (await fetch("/api/config")).json();
  $("mode").textContent = config.fake ? "FAKE services (no Modal)" : "Modal services";
  $("mode").className = `badge ${config.fake ? "fake" : "real"}`;
  $("costNote").textContent = config.fake
    ? "Local fakes: tones instead of speech, loudness instead of turn detection."
    : "Start call wakes the Modal services. Hang up stops their containers immediately.";
  return config;
}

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
  const timer = setInterval(() => {
    service(name, "wait", `starting… ${Math.round((performance.now() - t0) / 1000)} s`);
  }, 1000);
  service(name, "wait", "starting… 0 s");
  try {
    const result = await (await fetch(`/api/wake/${name}`, { method: "POST", signal })).json();
    if (!result.ok) throw new Error(result.error);
    service(name, "ok", `ready (answered after ${result.seconds[name]} s)`);
    return true;
  } catch (err) {
    if (err.name === "AbortError") {
      service(name, "", "–");
      return false;
    }
    service(name, "bad", "not reachable");
    logLine(`${name} wake failed: ${err.message}`, "error");
    return false;
  } finally {
    clearInterval(timer);
  }
}

async function startAudio() {
  call.micCtx = new AudioContext({ sampleRate: 16000 });
  call.playerCtx = new AudioContext({ sampleRate: 24000 });
  await call.micCtx.audioWorklet.addModule("/static/capture-worklet.js");
  await call.playerCtx.audioWorklet.addModule("/static/player-worklet.js");
  call.stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const source = call.micCtx.createMediaStreamSource(call.stream);
  call.capture = new AudioWorkletNode(call.micCtx, "capture");
  const mute = call.micCtx.createGain();
  mute.gain.value = 0;
  source.connect(call.capture).connect(mute).connect(call.micCtx.destination);
  call.capture.port.onmessage = (event) => {
    level($("micLevel"), event.data.rms);
    if (call.ready && call.ws && call.ws.readyState === WebSocket.OPEN) call.ws.send(event.data.pcm);
  };
  call.player = new AudioWorkletNode(call.playerCtx, "player", { outputChannelCount: [1] });
  call.player.connect(call.playerCtx.destination);
  call.player.port.onmessage = (event) => {
    const msg = event.data;
    if (msg.type !== "played" && msg.type !== "paused") return;
    if (!msg.playing) level($("agentLevel"), 0);
    if (call.ws && call.ws.readyState === WebSocket.OPEN) {
      call.ws.send(JSON.stringify({ type: msg.type, id: msg.id, samples: msg.samples }));
    }
  };
}

function playAgent(buffer) {
  const pcm = new Int16Array(buffer);
  const samples = new Float32Array(pcm.length);
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) {
    samples[i] = pcm[i] / 32768;
    sum += samples[i] * samples[i];
  }
  if (!call.playbackPaused) level($("agentLevel"), Math.sqrt(sum / Math.max(1, pcm.length)));
  call.player.port.postMessage({ type: "push", samples }, [samples.buffer]);
}

function stopWaiting(reply) {
  if (!reply.timer) return;
  clearInterval(reply.timer);
  reply.timer = null;
  reply.waiting.remove();
}

function onEvent(ev) {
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
    case "turn":
      logLine(`${ev.event}${ev.how ? ` (${ev.how})` : ""}${ev.trigger ? ` (${ev.trigger})` : ""} @ ${ev.end_ms} ms`);
      if (ev.event === "turn_start") {
        if (!youTurn) youTurn = addTurn("you", "You");
        youTurn.querySelector(".body").textContent = "speaking…";
        setState("you are speaking");
      } else if (ev.event === "turn_end") {
        setState("agent is thinking");
      }
      break;
    case "reply_start": {
      if (youTurn) youTurn.querySelector(".body").textContent = `${ev.caller_audio_s} s of audio sent to the Thinker`;
      const lastYouTurn = youTurn;
      youTurn = null;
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
      if (!call.playbackPaused) setState("agent is speaking");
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
        setState("agent is speaking");
        logLine(`agent resumed after ${ev.paused_ms} ms`);
      } else {
        level($("agentLevel"), 0);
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
      if (!call.playbackPaused) setState("listening");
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
  resetTranscriptState();
  $("transcript").replaceChildren();
  try {
    const config = await loadConfig();
    if (config.fake) for (const name of ["atd", "thinker", "tts"]) service(name, "ok", "fake");
    else {
      // The microphone and the call start only once all three services answer.
      setState("waking services…");
      $("hangup").disabled = false; // lets the caller give up while waiting
      const attempt = call.attempt = (call.attempt || 0) + 1;
      const failed = await wake();
      if (attempt !== call.attempt || call.hangingUp || !call.wakeAbort) return; // hung up meanwhile
      if (failed.length) throw new Error(`not ready: ${failed.join(", ")}`);
      logLine("all services ready, starting the call");
    }
    await startAudio();
    setState("connecting");
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    call.ws = ws;
    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) playAgent(event.data);
      else onEvent(JSON.parse(event.data));
    };
    ws.onopen = () => sendPrompt();
    ws.onclose = () => { logLine("call ended"); hangup(); };
    ws.onerror = () => logLine("WebSocket error", "error");
    $("hangup").disabled = false;
  } catch (err) {
    logLine(`cannot start: ${err.message}`, "error");
    await hangup();
  }
}

async function hangup() {
  if (call.hangingUp) return;
  call.hangingUp = true;
  $("hangup").disabled = true;
  call.ready = false;
  call.attempt = (call.attempt || 0) + 1;
  if (call.wakeAbort) { call.wakeAbort.abort(); call.wakeAbort = null; }
  if (call.ws) { const ws = call.ws; call.ws = null; ws.onclose = null; ws.close(); }
  prompt.applied = null;
  markPrompt();
  resetTranscriptState();
  if (call.stream) call.stream.getTracks().forEach((t) => t.stop());
  for (const ctx of [call.micCtx, call.playerCtx]) if (ctx) await ctx.close().catch(() => {});
  Object.assign(call, { micCtx: null, playerCtx: null, stream: null, capture: null, player: null });
  level($("micLevel"), 0);
  level($("agentLevel"), 0);
  setState("stopping containers…");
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
loadConfig().catch(() => {});
loadPrompts().catch((err) => logLine(`cannot load prompts: ${err.message}`, "error"));
