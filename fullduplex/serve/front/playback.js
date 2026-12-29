// All times are in seconds on the output AudioContext clock.
const MIN_DELAY = 0.12;
const MAX_DELAY = 0.2;
const FADE = 0.004;

export class Playback {
  constructor(context, destination, rate) {
    this.context = context;
    this.destination = destination;
    this.rate = rate;
    this.delay = MIN_DELAY;
    this.end = 0;
  }

  play(pcm) {
    if (!pcm.length) return;
    const ctx = this.context;
    const duration = pcm.length / this.rate;
    const speaking = pcm.some((value) => Math.abs(value) > 50);
    const now = ctx.currentTime;

    // Predict arrival from the media clock. Follow earlier packets immediately
    // and allow 1 ms/s of clock drift when packets arrive later.
    let expected = Math.min(now, (this.expected ?? now) + duration * 0.001);
    const late = now - expected;
    const underrun = this.end > 0 && this.end < now + FADE;
    if (underrun) {
      this.delay = MAX_DELAY;
      // Rebase after a long stall instead of chasing a clock that's in the past.
      if (late >= MAX_DELAY) expected = now;
    } else {
      // Keep 80 ms of headroom after a late packet. Release 5 ms/s on a stable link.
      const release = this.delay - duration * 0.005;
      this.delay = Math.min(MAX_DELAY, Math.max(MIN_DELAY, late + 0.08, release));
    }
    this.expected = expected + duration;

    // Adjust the reserve in silence. Never shorten a spoken packet or split a
    // continuous phrase to chase a change in network timing.
    const target = expected + this.delay;
    let start = this.end;
    if (!this.end || underrun) start = Math.max(now + 0.01, target);
    if (!speaking) start = Math.max(start, target);
    const align = (time) => Math.round(time * ctx.sampleRate) / ctx.sampleRate;
    start = align(start);
    const end = align((speaking ? start : target) + duration);
    if (end <= start) return;

    const count = Math.min(pcm.length, Math.round((end - start) * this.rate));
    if (!count) return;
    const buffer = ctx.createBuffer(1, count, this.rate);
    const out = buffer.getChannelData(0);
    for (let i = 0; i < count; i++) out[i] = pcm[i] / 32768;
    const node = ctx.createBufferSource();
    node.buffer = buffer;
    const gain = ctx.createGain();
    node.connect(gain).connect(this.destination);

    // Smooth gaps and speech onsets. Keep joins inside a phrase at full gain.
    if (this.tail && start === this.end && speaking === this.speaking) {
      this.tail.cancelScheduledValues(this.fadeAt);
    } else {
      gain.gain.value = 0;
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(1, Math.min(start + FADE, (start + end) / 2));
    }
    this.fadeAt = Math.max(end - FADE, (start + end) / 2);
    this.tail = gain.gain;
    this.tail.setValueAtTime(1, this.fadeAt);
    this.tail.linearRampToValueAtTime(0, end);
    node.start(start);
    // Explicit boundaries prevent one-sample overlaps when resampling to 48 kHz.
    node.stop(end);
    this.end = end;
    this.speaking = speaking;
    return { start, speaking, samples: pcm.subarray(0, count) };
  }
}
