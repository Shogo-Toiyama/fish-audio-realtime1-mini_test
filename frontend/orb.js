// Orb view on a light background.
// Top: a floating cloud of dots shaped like a sphere. It hovers in place and ripples with the AGENT's voice only.
// Below it: a dotted wave for the USER's voice (the microphone).
// app.js feeds it: Orb.levels.mic / Orb.levels.agent (0..1), Orb.setPhase(...), Orb.setCaption(...).
"use strict";

const Orb = (() => {
  // [top colour, bottom colour] per phase: the dots fade from one to the other down the sphere.
  const COLORS = {
    idle: [[140, 180, 240], [175, 165, 235]],
    waking: [[150, 190, 245], [180, 170, 240]],
    connecting: [[150, 190, 245], [180, 170, 240]],
    listening: [[110, 190, 245], [140, 175, 245]],
    you: [[110, 190, 245], [140, 175, 245]],
    thinking: [[150, 160, 250], [200, 150, 240]],
    agent: [[70, 140, 250], [130, 120, 245]],
    stopping: [[190, 200, 220], [200, 200, 225]],
  };
  const LABELS = {
    idle: "idle", waking: "waking services…", connecting: "connecting", listening: "listening",
    you: "you are speaking", thinking: "thinking", agent: "agent is speaking", stopping: "stopping…",
  };
  const BANDS = 5, LEVELS = 5;

  // A sphere of dots laid out in rings (like latitude lines), plus a few loose dots floating around it.
  const ROWS = window.innerWidth < 600 ? 46 : 62;
  const grid = [];
  const fuzz = [];
  const rand = (n) => { const v = Math.sin(n * 12.9898) * 43758.5453; return v - Math.floor(v); };
  for (let row = 0; row < ROWS; row++) {
    const theta = (Math.PI * (row + 0.5)) / ROWS;
    const count = Math.max(1, Math.round(2 * ROWS * Math.sin(theta)));
    for (let k = 0; k < count; k++) {
      const phi = ((k + (row % 2) * 0.5) / count) * Math.PI * 2;
      grid.push({ x: Math.sin(theta) * Math.cos(phi), y: Math.cos(theta), z: Math.sin(theta) * Math.sin(phi), seed: rand(row * 131 + k) });
    }
  }
  for (let i = 0; i < ROWS * 11; i++) {
    const y = 1 - 2 * rand(i * 3 + 1), r = Math.sqrt(1 - y * y), phi = rand(i * 3 + 2) * Math.PI * 2;
    fuzz.push({ x: r * Math.cos(phi), y, z: r * Math.sin(phi), seed: rand(i * 3 + 3) });
  }

  const canvas = document.getElementById("orb");
  const ctx = canvas.getContext("2d");
  const state = {
    phase: "idle", level: 0, wave: 0, waveTime: 0, textH: 140, time: 0, last: 0, visible: true, raf: 0, w: 0, h: 0, dpr: 1,
    top: COLORS.idle[0].slice(), bottom: COLORS.idle[1].slice(),
  };
  const api = { levels: { mic: 0, agent: 0 } };
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const buckets = Array.from({ length: BANDS * LEVELS }, () => []);

  function resize() {
    const rect = canvas.getBoundingClientRect();
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);
    state.w = rect.width;
    state.h = rect.height;
    state.textH = document.querySelector(".orb-text")?.offsetHeight || 140;
    canvas.width = Math.max(1, Math.round(rect.width * state.dpr));
    canvas.height = Math.max(1, Math.round(rect.height * state.dpr));
  }

  function targetLevel() {
    // Measured on the audio actually being played, so it counts in any phase. The user's voice has its own wave.
    return api.levels.agent;
  }

  // Smooth, slowly changing bumps over the sphere, from a few sines of the position and time.
  // low = broad swells, mid = ripples, fine = the rough edge that shows when the voice is loud.
  function bumps(x, y, z, seed, t) {
    const low = (Math.sin(2.3 * x + 1.7 * y + t * 0.6) + Math.sin(2.9 * y - 2.1 * z - t * 0.5 + 2) + Math.sin(3.1 * z + 1.3 * x + t * 0.7 + 4)) / 3;
    const mid = Math.sin(6.2 * x - 5.1 * y + t * 1.1) * Math.sin(5.5 * z + 4.3 * y - t * 0.9);
    const fine = Math.sin(14 * x + 11 * z + t * 2.2 + seed * 6) * Math.sin(13 * y - 9 * z - t * 1.8);
    return [low, mid, fine];
  }

  function frame(now) {
    state.raf = 0;
    if (!state.visible || document.hidden) return;
    const dt = Math.min(0.05, (now - (state.last || now)) / 1000);
    state.last = now;

    const motion = reduceMotion.matches ? 0.3 : 1;
    // Quick to rise, slower to fall, so the orb breathes with the voice.
    const target = targetLevel();
    state.level += (target - state.level) * Math.min(1, dt * (target > state.level ? 14 : 5));
    const busy = state.phase === "thinking" || state.phase === "waking" || state.phase === "connecting";
    const pulse = busy ? 0.5 + 0.5 * Math.sin(state.time * 2.6) : 0;
    const energy = state.level + pulse * 0.12;
    state.time += dt * motion * (1 + state.level * 1.6 + (busy ? 0.6 : 0));
    const t = state.time;

    const goal = COLORS[state.phase] || COLORS.idle;
    for (let c = 0; c < 3; c++) {
      state.top[c] += (goal[0][c] - state.top[c]) * Math.min(1, dt * 4);
      state.bottom[c] += (goal[1][c] - state.bottom[c]) * Math.min(1, dt * 4);
    }

    // Hover in place: a slow sway and bob instead of a spin.
    const yaw = 0.32 * Math.sin(t * 0.27) + 0.1 * Math.sin(t * 0.61);
    const pitch = 0.28 + 0.08 * Math.sin(t * 0.21);
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw), cosX = Math.cos(pitch), sinX = Math.sin(pitch);

    const { w, h, dpr } = state;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    // Layout, top to bottom: the orb, the user's wave, then the label and caption (a fixed-height block).
    const waveH = Math.max(72, Math.min(180, h * 0.24));
    const room = Math.max(80, h - state.textH - waveH - 12);
    const radius = Math.min(w * 0.33, room * 0.4) * (1 + 0.018 * Math.sin(t * 0.9) + energy * 0.05);
    const cx = w / 2, cy = room / 2 + 4 + 5 * Math.sin(t * 0.7);

    const ampLow = 0.04 + 0.1 * energy, ampMid = 0.012 + 0.07 * energy, ampFine = 0.06 * energy;
    for (const b of buckets) b.length = 0;
    const base = Math.max(0.7, radius / 150);

    const place = (p, extra) => {
      const [low, mid, fine] = bumps(p.x, p.y, p.z, p.seed, t);
      // The rough, broken-up look is strongest at the silhouette (where the surface faces sideways).
      const facing = Math.abs(p.y * sinX + (-p.x * sinY + p.z * cosY) * cosX);
      const rim = 0.35 + 1.3 * (1 - facing);
      const r = 1 + ampLow * low + (ampMid * mid + ampFine * fine) * rim + extra * (0.5 + rim * 0.5);
      const x = p.x * r, y = p.y * r, z = p.z * r;
      const x1 = x * cosY + z * sinY, z1 = -x * sinY + z * cosY;
      const y2 = y * cosX - z1 * sinX, z2 = y * sinX + z1 * cosX;
      const depth = Math.max(0, Math.min(1, (z2 + 1.3) / 2.6)); // 0 far .. 1 near
      const band = Math.min(BANDS - 1, Math.floor(((p.y + 1) / 2) * BANDS));
      const level = Math.min(LEVELS - 1, Math.floor(depth * LEVELS));
      buckets[band * LEVELS + level].push(cx + x1 * radius, cy - y2 * radius, base * (0.55 + depth * 0.9) * (1 + energy * 0.35));
    };
    for (const p of grid) place(p, 0);
    for (const p of fuzz) {
      // Loose dots drift off the surface, further out when the voice is loud.
      const drift = 0.5 + 0.5 * Math.sin(t * 0.8 + p.seed * 40);
      place(p, 0.02 + (0.03 + 0.22 * energy) * drift);
    }

    for (let band = 0; band < BANDS; band++) {
      const mix = (band + 0.5) / BANDS; // band 0 is the bottom of the sphere
      const rgb = [0, 1, 2].map((c) => Math.round(state.top[c] * mix + state.bottom[c] * (1 - mix)));
      for (let level = 0; level < LEVELS; level++) {
        const list = buckets[band * LEVELS + level];
        if (!list.length) continue;
        ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${(0.32 + 0.66 * (level / (LEVELS - 1))).toFixed(2)})`;
        ctx.beginPath();
        for (let i = 0; i < list.length; i += 3) {
          ctx.moveTo(list[i] + list[i + 2], list[i + 1]);
          ctx.arc(list[i], list[i + 1], list[i + 2], 0, Math.PI * 2);
        }
        ctx.fill();
      }
    }
    drawWave(dt, t, w, h - state.textH - waveH / 2 - 4, waveH);
    schedule();
  }

  // A field of dots matches the orb's texture, with green for the caller.
  function drawWave(dt, t, w, cy, height) {
    const target = api.levels.mic;
    state.wave += (target - state.wave) * Math.min(1, dt * (target > state.wave ? 18 : 6));
    state.waveTime += dt * (reduceMotion.matches ? 0.3 : 1) * (1.2 + state.wave * 3);
    const wt = state.waveTime;
    const pad = Math.min(24, w * 0.06), span = w - pad * 2;
    const steps = Math.max(48, Math.round(span / 4.5)), lines = 11;
    const amp = height * 0.62 * Math.min(1, Math.pow(state.wave * 2.2, 0.65));
    for (let i = 0; i < lines; i++) {
      const k = (i / (lines - 1)) * 2 - 1;
      const mix = i / (lines - 1);
      const rgb = [0, 1, 2].map(c => Math.round([34, 197, 94][c] * (1 - mix) + [110, 210, 160][c] * mix));
      ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${0.48 + 0.38 * (1 - Math.abs(k))})`;
      ctx.beginPath();
      for (let s = 0; s <= steps; s++) {
        const u = s / steps;
        const edge = Math.pow(Math.sin(Math.PI * u), 1.4);
        const body = 0.55 + 0.45 * Math.sin(u * 7 + wt * 0.8) * Math.cos(u * 3 - wt * 0.5);
        const swing = 0.62 * Math.sin(u * 13 + wt * 2.1 + k * 1.1) + 0.38 * Math.sin(u * 23 - wt * 1.6 + k * 1.9);
        const x = pad + u * span;
        const y = cy + amp * edge * body * swing * (1 - 0.22 * Math.abs(k)) + 1.5 * k;
        const radius = (1 + 0.65 * (1 - Math.abs(k))) * (0.45 + 0.55 * edge);
        ctx.moveTo(x + radius, y);
        ctx.arc(x, y, radius, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }

  function schedule() {
    if (!state.raf && state.visible && !document.hidden) state.raf = requestAnimationFrame(frame);
  }

  const stateEl = document.getElementById("orbState");
  const captionEl = document.getElementById("orbCaption");

  api.setPhase = (phase) => {
    state.phase = phase in COLORS ? phase : "idle";
    stateEl.textContent = LABELS[state.phase];
  };
  api.setCaption = (text) => { captionEl.textContent = text || ""; };
  // The view switcher tells the orb when it is on screen, so a hidden canvas costs nothing.
  api.setVisible = (visible) => {
    state.visible = visible;
    if (visible) { resize(); state.last = 0; schedule(); }
  };

  new ResizeObserver(resize).observe(canvas);
  document.addEventListener("visibilitychange", () => { state.last = 0; schedule(); });
  resize();
  schedule();
  return api;
})();
