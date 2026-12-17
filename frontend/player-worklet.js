// Agent playback at 24 kHz: a queue of Float32 chunks. Counts only samples that were really played
// (not silence while the queue is empty) and reports the total every ~100 ms; "flush" empties the queue.
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0; // read position in queue[0]
    this.played = 0; // samples played in total
    this.sinceReport = 0;
    this.wasPlaying = false;
    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === "push") {
        this.queue.push(msg.samples);
      } else if (msg.type === "flush") {
        this.queue = [];
        this.offset = 0;
        this.report();
      }
    };
  }

  report() {
    this.port.postMessage({ type: "played", samples: this.played, playing: this.queue.length > 0 });
    this.sinceReport = 0;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let written = 0;
    while (written < out.length && this.queue.length > 0) {
      const head = this.queue[0];
      const n = Math.min(out.length - written, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + n), written);
      written += n;
      this.offset += n;
      if (this.offset >= head.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    out.fill(0, written);
    this.played += written;
    this.sinceReport += out.length;
    const playing = this.queue.length > 0;
    if (this.sinceReport >= 2400 || playing !== this.wasPlaying) this.report();
    this.wasPlaying = playing;
    return true;
  }
}

registerProcessor("player", PlayerProcessor);
