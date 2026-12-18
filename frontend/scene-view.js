// Live processing graph and a plain-language history for the current call.
"use strict";

const SceneView = (() => {
  const work = new Map();
  const cards = Object.fromEntries(["atd", "thinker", "tts"].map(name => [name, document.getElementById(`scene-${name}`)]));
  const steps = { tool: "Tool", plan: "Plan search", search: "Web search", brief: "Prepare results", select_articles: "Select sources", fetch_article: "Read source", assess_evidence: "Check evidence", answer: "Prepare answer" };
  const final = new Set(["end", "cancel", "error"]);
  let online = false, turn = "listening", paused = false, playing = false, muted = false, message = "", historyCount = 0;

  function record(text) {
    const list = document.getElementById("sceneHistory");
    const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 40;
    const row = document.createElement("div");
    row.className = "scene-history-row";
    const time = document.createElement("time");
    time.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const content = document.createElement("span");
    content.textContent = text;
    row.append(time, content);
    list.append(row);
    if (nearBottom) list.scrollTop = list.scrollHeight;
    historyCount++;
  }
  function card(name, label, active) {
    const el = cards[name];
    el.classList.toggle("active", active);
    el.querySelector(".scene-label").textContent = label;
  }
  function renderBranches() {
    for (const box of document.querySelectorAll("[data-step]")) {
      const kind = box.dataset.step;
      const matches = [...work.values()].filter(item => item.kind === kind);
      const active = matches.filter(item => item.phase === "start");
      const last = active.at(-1) || matches.at(-1);
      box.classList.toggle("active", online && active.length > 0);
      box.classList.toggle("error", online && !active.length && last?.phase === "error");
      let label = !online ? "Waiting" : active.length ? (active.length > 1 ? `Running · ${active.length}` : "Running") : last ? ({ end: "Done", cancel: "Stopped", error: "Error" })[last.phase] || "Waiting" : "Waiting";
      if (active.length && kind === "search" && active.at(-1).query) label = active.at(-1).query;
      if (active.length && kind === "tool" && active.at(-1).name) label = active.at(-1).name.replaceAll("_", " ");
      box.querySelector(".scene-step-state").textContent = label;
      box.querySelector(".scene-step-state").title = label;
    }
    const playback = document.getElementById("scene-playback");
    playback.classList.toggle("active", online && playing && !paused);
    playback.querySelector(".scene-step-state").textContent = paused ? "Paused" : online && playing ? "Playing" : "Waiting";
  }
  function render() {
    const entries = [...work.values()].filter(item => item.phase === "start");
    const thinkers = entries.filter(item => item.kind === "thinker" && item.purpose !== "warmup");
    const tts = entries.filter(item => item.kind === "tts");
    const runningTools = entries.filter(item => steps[item.kind]);
    const decision = thinkers.some(item => item.purpose === "decision");
    card("atd", !online ? "Offline" : muted ? "Muted" : turn === "speaking" ? "Speech detected" : "Listening", online && !muted && turn === "speaking");
    card("thinker", !online ? "Offline" : decision ? "Understanding interruption" : thinkers.length ? "Working" : "Waiting", online && thinkers.length > 0);
    card("tts", !online ? "Offline" : tts.length ? "Generating speech" : "Waiting", online && tts.length > 0);
    renderBranches();
  }
  function clear() {
    work.clear(); online = false; turn = "listening"; paused = false; playing = false; muted = false; message = ""; historyCount = 0;
    document.getElementById("sceneHistory").replaceChildren();
    record("Start a call to see what happens.");
    render();
  }
  function end() {
    if (online) record("Call ended.");
    online = false; paused = false; playing = false;
    for (const item of work.values()) if (item.phase === "start") item.phase = "cancel";
    render();
  }
  function event(ev) {
    if (ev.type === "ready") { online = true; document.getElementById("sceneHistory").replaceChildren(); historyCount = 0; record("Call started. Listening for your voice."); }
    else if (ev.type === "activity") {
      if (ev.phase === "start") {
        work.set(ev.id, { ...ev.detail, kind: ev.kind, parent: ev.parent, phase: ev.phase });
        if (ev.kind === "thinker" || ev.kind === "tts") message = "";
        if (ev.kind === "thinker" && ev.detail?.purpose !== "warmup") record(ev.detail?.purpose === "decision" ? "Considering how to respond to your interruption." : "Thinker started preparing a response.");
        else if (ev.kind === "tts") record("Started generating speech.");
        else if (ev.kind === "tool") record(`Started ${ev.detail?.name?.replaceAll("_", " ") || "a tool"}.`);
        else if (ev.kind === "search") record(`Searching the web${ev.detail?.query ? ` for “${ev.detail.query}”` : ""}.`);
        else if (ev.kind === "plan") record("Planning the web search.");
        else if (ev.kind === "select_articles") record("Selecting sources to read.");
        else if (ev.kind === "assess_evidence") record("Checking the evidence.");
        else if (ev.kind === "answer") record("Preparing an answer from the research.");
        else if (ev.kind === "fetch_article") record(`Reading ${ev.detail?.site || "a source"}.`);
      } else if (work.has(ev.id)) {
        const item = work.get(ev.id);
        if (final.has(ev.phase)) {
          item.phase = ev.phase;
          if (item.kind === "tool") record(`${item.name?.replaceAll("_", " ") || "Tool"} ${ev.phase === "end" ? "finished" : ev.phase === "cancel" ? "stopped" : "failed"}.`);
          else if (item.kind === "search") record(ev.phase === "end" ? `Search finished${Number.isFinite(ev.detail?.results) ? ` with ${ev.detail.results} results` : ""}.` : ev.phase === "cancel" ? "Search stopped." : "Search failed.");
        } else if (ev.phase === "reasoning") item.reasoning = true;
      }
    } else if (ev.type === "turn") {
      if (ev.event === "turn_start" || ev.event === "resumed") { turn = "speaking"; message = ""; if (ev.event === "turn_start" && !playing) record("Speech detected. Listening to your turn."); }
      else if (ev.event === "turn_end") { turn = "listening"; record("Your turn ended."); }
    } else if (ev.type === "pause") { paused = true; message = ""; record("Speech detected; playback paused."); }
    else if (ev.type === "resume") { paused = false; turn = "listening"; message = "Continuing the previous response."; record("Resuming the previous response."); }
    else if (ev.type === "barge_in") { paused = false; message = "Response interrupted. Preparing for your new turn."; record(ev.reason === "decision_error" ? "Interruption decision failed; stopped the previous response." : "Interruption detected; stopped the previous response and preparing a new reply."); }
    else if (ev.type === "flush") { playing = false; }
    else if (ev.type === "error") { message = `A problem occurred in ${ev.where}.`; record(`A problem occurred in ${ev.where}.`); }
    render();
  }
  function playback(value) { if (value && !playing && !paused) record("Playing the response."); playing = value; if (value) message = ""; render(); }
  function mute(value) { muted = value; render(); }
  document.getElementById("sceneExpand").addEventListener("click", (event) => {
    const button = event.currentTarget;
    const expanded = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", String(expanded));
    button.textContent = expanded ? "Collapse" : "Expand";
    const list = document.getElementById("sceneHistory");
    list.classList.toggle("expanded", expanded);
    list.scrollTop = list.scrollHeight;
  });
  clear();
  return { event, clear, end, playback, mute };
})();
