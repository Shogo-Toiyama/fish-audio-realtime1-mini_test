const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function player() {
  const reports = [];
  let Processor;
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../player-worklet.js"), "utf8"), {
    sampleRate: 24000,
    AudioWorkletProcessor: class {
      port = { postMessage: event => reports.push({ ...event }) };
    },
    registerProcessor: (_name, type) => { Processor = type; },
  });
  const worklet = new Processor();
  return {
    reports,
    receive: data => worklet.port.onmessage({ data }),
    render(count) {
      const output = new Float32Array(count);
      worklet.process([], [[output]]);
      return [...output];
    },
  };
}

test("pause reports the current cursor, new audio queues and repeated rewinds replay PCM", () => {
  const p = player();
  p.receive({ type: "push", samples: Float32Array.of(1, 2, 3, 4) });
  assert.deepEqual(p.render(2), [1, 2]);
  p.receive({ type: "pause", id: 1 });
  assert.deepEqual(p.reports.at(-1), { type: "paused", id: 1, samples: 2 });
  p.receive({ type: "push", samples: Float32Array.of(5, 6) });
  assert.deepEqual(p.render(3), [0, 0, 0]);
  p.receive({ type: "resume", samples: 1 });
  assert.deepEqual(p.render(4), [2, 3, 4, 5]);
  p.receive({ type: "pause", id: 2 });
  assert.deepEqual(p.reports.at(-1), { type: "paused", id: 2, samples: 5 });
  p.receive({ type: "resume", samples: 4 });
  assert.deepEqual(p.render(3), [5, 6, 0]);
});

test("flush discards paused PCM and aligns the next reply to the stop cursor", () => {
  const p = player();
  p.receive({ type: "push", samples: Float32Array.of(1, 2, 3) });
  assert.deepEqual(p.render(1), [1]);
  p.receive({ type: "pause", id: 1 });
  p.receive({ type: "flush", samples: 1 });
  assert.deepEqual(p.render(2), [0, 0]);
  p.receive({ type: "push", samples: Float32Array.of(4, 5) });
  assert.deepEqual(p.render(3), [4, 5, 0]);
  assert.deepEqual(p.reports.at(-1), { type: "played", samples: 3, playing: false });
});
