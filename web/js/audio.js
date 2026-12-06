// All sound is synthesized with WebAudio: no audio files, no licences.
// Effects are short; music only plays during the dance game and short jingles,
// because the staff hear this corner all day.

const NOTE = (n) => 440 * Math.pow(2, (n - 69) / 12); // MIDI note -> Hz

export class AudioEngine {
  constructor(cfg = {}) {
    this.cfg = cfg;
    this.ctx = null;
    this.music = null;
  }

  _ensure() {
    if (!this.cfg.enabled) return null;
    if (!this.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      this.ctx = new Ctx();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.cfg.volume ?? 0.6;
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.ratio.value = 4;
      this.master.connect(comp).connect(this.ctx.destination);
      this.sfx = this.ctx.createGain();
      this.sfx.connect(this.master);
      this.musicBus = this.ctx.createGain();
      this.musicBus.gain.value = this.cfg.musicVolume ?? 0.45;
      this.musicBus.connect(this.master);
      this._noise = this._makeNoise();
    }
    if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  unlock() {
    this._ensure();
  }

  quiet() {
    const from = this.cfg.quietFrom, to = this.cfg.quietTo;
    if (!from || !to) return false;
    const now = new Date();
    const minutes = now.getHours() * 60 + now.getMinutes();
    const parse = (s) => { const [h, m] = s.split(":").map(Number); return h * 60 + (m || 0); };
    const a = parse(from), b = parse(to);
    return a <= b ? minutes >= a && minutes < b : minutes >= a || minutes < b;
  }

  get time() {
    return this.ctx ? this.ctx.currentTime : 0;
  }

  _makeNoise() {
    const len = this.ctx.sampleRate;
    const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  _tone(freq, start, dur, { type = "sine", gain = 0.25, attack = 0.005, release = 0.12, glide = null, bus = null, detune = 0 } = {}) {
    const ctx = this.ctx;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, start);
    if (glide) osc.frequency.exponentialRampToValueAtTime(glide, start + dur);
    osc.detune.value = detune;
    g.gain.setValueAtTime(0.0001, start);
    g.gain.exponentialRampToValueAtTime(gain, start + attack);
    g.gain.setValueAtTime(gain, start + Math.max(attack, dur - release));
    g.gain.exponentialRampToValueAtTime(0.0001, start + dur);
    osc.connect(g).connect(bus || this.sfx);
    osc.start(start);
    osc.stop(start + dur + 0.02);
  }

  _noiseHit(start, dur, { freq = 6000, q = 0.8, gain = 0.2, type = "highpass", bus = null } = {}) {
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this._noise;
    const filter = ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = freq;
    filter.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(gain, start);
    g.gain.exponentialRampToValueAtTime(0.0001, start + dur);
    src.connect(filter).connect(g).connect(bus || this.sfx);
    src.start(start, Math.random() * 0.5);
    src.stop(start + dur + 0.02);
  }

  play(name) {
    const ctx = this._ensure();
    if (!ctx || this.quiet()) return;
    const t = ctx.currentTime + 0.01;
    switch (name) {
      case "join": // someone stepped in
        this._tone(NOTE(76), t, 0.18, { type: "sine", gain: 0.12 });
        this._tone(NOTE(83), t + 0.09, 0.26, { type: "sine", gain: 0.1 });
        break;
      case "invite":
        this._noiseHit(t, 0.35, { freq: 1200, type: "bandpass", q: 0.7, gain: 0.08 });
        [72, 76, 79].forEach((n, i) => this._tone(NOTE(n), t + i * 0.07, 0.3, { type: "triangle", gain: 0.11 }));
        break;
      case "tick":
        this._tone(NOTE(88), t, 0.05, { type: "square", gain: 0.04, release: 0.04 });
        break;
      case "count":
        this._tone(NOTE(72), t, 0.16, { type: "triangle", gain: 0.22 });
        break;
      case "go":
        this._tone(NOTE(84), t, 0.42, { type: "triangle", gain: 0.24 });
        this._tone(NOTE(79), t, 0.42, { type: "sine", gain: 0.12 });
        break;
      case "pop":
        this._tone(NOTE(79), t, 0.12, { type: "sine", gain: 0.2, glide: NOTE(91) });
        break;
      case "sparkle":
        for (let i = 0; i < 5; i++) this._tone(NOTE(91 + Math.floor(Math.random() * 8)), t + i * 0.04, 0.12, { type: "sine", gain: 0.06 });
        break;
      case "perfect":
        [79, 83, 86, 91].forEach((n, i) => this._tone(NOTE(n), t + i * 0.045, 0.2, { type: "triangle", gain: 0.12 }));
        break;
      case "good":
        this._tone(NOTE(79), t, 0.14, { type: "triangle", gain: 0.12 });
        this._tone(NOTE(84), t + 0.06, 0.18, { type: "triangle", gain: 0.1 });
        break;
      case "miss":
        this._tone(NOTE(55), t, 0.22, { type: "sawtooth", gain: 0.05, glide: NOTE(48) });
        break;
      case "success":
        [72, 76, 79, 84].forEach((n, i) => this._tone(NOTE(n), t + i * 0.09, 0.5, { type: "triangle", gain: 0.14 }));
        this._tone(NOTE(48), t, 0.8, { type: "sine", gain: 0.12 });
        break;
      case "fanfare":
        [[67, 0], [72, 0.12], [76, 0.24], [79, 0.36], [84, 0.52]].forEach(([n, d]) =>
          this._tone(NOTE(n), t + d, d === 0.52 ? 0.9 : 0.2, { type: "sawtooth", gain: 0.07 }));
        [60, 64, 67].forEach((n) => this._tone(NOTE(n), t + 0.52, 0.9, { type: "triangle", gain: 0.08 }));
        this._noiseHit(t + 0.52, 0.6, { freq: 7000, gain: 0.05 });
        break;
      case "fail":
        [67, 63, 60].forEach((n, i) => this._tone(NOTE(n), t + i * 0.16, 0.3, { type: "triangle", gain: 0.12 }));
        break;
      case "whoosh":
        this._noiseHit(t, 0.5, { freq: 900, type: "bandpass", q: 0.6, gain: 0.1 });
        break;
      default:
        break;
    }
  }

  /** Starts a 4-on-the-floor loop. Returns {start, beat} in AudioContext seconds. */
  startMusic(bpm = 112) {
    const ctx = this._ensure();
    this.stopMusic();
    const beat = 60 / bpm;
    // A suspended context (no user gesture yet, outside kiosk mode) does not advance its clock,
    // so the game would freeze; then keep time with performance.now() and stay silent.
    const audible = !!ctx && ctx.state === "running" && !this.quiet();
    if (!audible) {
      const perfClock = () => performance.now() / 1000;
      return { start: perfClock() + 0.12, beat, clock: perfClock };
    }
    const start = ctx.currentTime + 0.12;
    const state = { bpm, beat, start, step: 0, timer: null };
    this.music = state;

    const sixteenth = beat / 4;
    // A minor: Am F C G
    const roots = [45, 41, 48, 43];
    const chords = [[57, 60, 64], [53, 57, 60], [55, 60, 64], [55, 59, 62]];
    const lead = [69, 72, 76, 72, 74, 72, 69, 67];
    const schedule = () => {
      const horizon = ctx.currentTime + 0.15;
      while (start + state.step * sixteenth < horizon) {
        const s = state.step;
        const time = start + s * sixteenth;
        const inBar = s % 16;
        const bar = Math.floor(s / 16) % 4;
        const bus = this.musicBus;
        if (inBar % 4 === 0) {
          this._tone(150, time, 0.22, { type: "sine", gain: 0.55, glide: 45, attack: 0.002, release: 0.18, bus });
        }
        if (inBar === 4 || inBar === 12) this._noiseHit(time, 0.16, { freq: 1800, type: "bandpass", q: 0.9, gain: 0.22, bus });
        if (inBar % 2 === 1) this._noiseHit(time, 0.04, { freq: 8000, gain: inBar % 4 === 3 ? 0.07 : 0.035, bus });
        if (inBar % 4 === 2 || inBar === 15) {
          this._tone(NOTE(roots[bar]), time, sixteenth * 1.8, { type: "sawtooth", gain: 0.09, attack: 0.004, release: 0.06, bus });
        }
        if (inBar === 6 || inBar === 14) {
          for (const n of chords[bar]) this._tone(NOTE(n), time, sixteenth * 1.2, { type: "square", gain: 0.025, release: 0.05, bus });
        }
        if (Math.floor(s / 64) % 2 === 1 && inBar % 2 === 0) {
          this._tone(NOTE(lead[(s / 2) % lead.length]), time, sixteenth * 1.6, { type: "triangle", gain: 0.05, bus });
        }
        state.step++;
      }
    };
    schedule();
    state.timer = setInterval(schedule, 25);
    return { start, beat, clock: () => this.ctx.currentTime };
  }

  stopMusic() {
    if (this.music?.timer) clearInterval(this.music.timer);
    this.music = null;
  }
}
