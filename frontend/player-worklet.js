// The cursor is an absolute position in the 24 kHz PCM stream, excluding silence.
// Keep recent PCM so a resume can replay the start of the interrupted word or sentence.
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunks = [];
    this.cursor = 0;
    this.end = 0;
    this.head = 0;
    this.paused = false;
    this.sinceReport = 0;
    this.wasPlaying = false;
    this.port.onmessage = ({ data: msg }) => {
      switch (msg.type) {
        case "push":
          this.chunks.push({ start: this.end, samples: msg.samples });
          this.end += msg.samples.length;
          break;
        case "pause":
          this.paused = true;
          this.port.postMessage({ type: "paused", id: msg.id, samples: this.cursor });
          break;
        case "resume":
          if (Number.isInteger(msg.samples)) {
            this.cursor = Math.max(this.chunks[0]?.start ?? this.cursor, Math.min(this.cursor, msg.samples));
          }
          this.head = this.chunks.findIndex(chunk => chunk.start + chunk.samples.length > this.cursor);
          if (this.head < 0) this.head = this.chunks.length;
          this.paused = false;
          this.report();
          break;
        case "flush":
          this.chunks = [];
          this.head = 0;
          this.cursor = this.end = msg.samples;
          this.paused = false;
          this.report();
          break;
      }
    };
  }

  get playing() {
    return !this.paused && this.cursor < this.end;
  }

  report() {
    this.port.postMessage({ type: "played", samples: this.cursor, playing: this.playing });
    this.sinceReport = 0;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let written = 0;
    while (written < out.length && this.playing) {
      const chunk = this.chunks[this.head];
      const offset = this.cursor - chunk.start;
      const n = Math.min(out.length - written, chunk.samples.length - offset);
      out.set(chunk.samples.subarray(offset, offset + n), written);
      written += n;
      this.cursor += n;
      if (offset + n === chunk.samples.length) this.head++;
    }
    out.fill(0, written);
    if (!this.paused) {
      // Keep 12 seconds of rendered audio and all queued audio.
      const keepAfter = this.cursor - 12 * sampleRate;
      while (this.head > 0 && this.chunks[0].start + this.chunks[0].samples.length < keepAfter) {
        this.chunks.shift();
        this.head--;
      }
      this.sinceReport += out.length;
      const drained = written > 0 && !this.playing;
      if (drained || this.sinceReport >= 2400 || this.playing !== this.wasPlaying) this.report();
    }
    this.wasPlaying = this.playing;
    return true;
  }
}

registerProcessor("player", PlayerProcessor);
