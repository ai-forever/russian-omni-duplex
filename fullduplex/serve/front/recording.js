const downloads = document.getElementById("downloads");
export function clearDownloads() {
  for (const item of downloads.children) URL.revokeObjectURL(item.href);
  downloads.replaceChildren();
}
export function download(name, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = a.textContent = name;
  downloads.append(a);
}

// A windowed sinc suppresses frequencies above the output Nyquist limit.
// Cache each fractional delay (320 phases for 22,050 Hz -> 16,000 Hz).
function downsample(input, rate, output) {
  const cutoff = 0.92 * 16000 / rate;
  const phases = new Map();
  const radius = 24;
  for (let i = 0; i < output.length / 2; i++) {
    const center = Math.floor(i * rate / 16000);
    const phase = i * rate % 16000;
    let kernel = phases.get(phase);
    if (!kernel) {
      kernel = new Float64Array(2 * radius);
      for (let j = 0; j < kernel.length; j++) {
        const x = j - radius + 1 - phase / 16000;
        const window = (1 + Math.cos(Math.PI * x / radius)) / 2;
        kernel[j] = window * (x ? Math.sin(Math.PI * cutoff * x) / (Math.PI * x) : cutoff);
      }
      phases.set(phase, kernel);
    }
    const start = center - radius + 1;
    let sum = 0;
    for (let j = Math.max(0, -start); j < Math.min(kernel.length, input.length - start); j++)
      sum += input[start + j] * kernel[j];
    output[2 * i + 1] = Math.max(-32768, Math.min(32767, Math.round(sum)));
  }
}

// Place playback on the same timeline as the microphone. Left = user, right = assistant.
export function stereoWave(chunks, replies, rate) {
  let end = 0;
  for (const [seconds, pcm] of replies)
    end = Math.max(end, Math.round(seconds * rate) + pcm.length);
  const length = Math.max(chunks.reduce((n, c) => n + c.length, 0), Math.ceil(end * 16000 / rate));
  const samples = new Int16Array(length * 2);
  let i = 0;
  for (const chunk of chunks) for (const x of chunk) samples[2 * i++] = x;
  if (end) {
    // Filter across packet boundaries so each packet does not start with silence.
    const input = new Int16Array(end);
    for (const [seconds, pcm] of replies) input.set(pcm, Math.round(seconds * rate));
    if (rate === 16000) {
      for (let j = 0; j < end; j++) samples[2 * j + 1] = input[j];
    } else {
      downsample(input, rate, samples);
    }
  }
  const header = new DataView(new ArrayBuffer(44));
  const tag = (pos, s) => [...s].forEach((c, j) => header.setUint8(pos + j, c.charCodeAt(0)));
  tag(0, "RIFF");
  tag(8, "WAVEfmt ");
  tag(36, "data");
  for (const [pos, n] of [
    [4, 36 + samples.byteLength],
    [16, 16],
    [24, 16000],
    [28, 64000],
    [40, samples.byteLength],
  ]) {
    header.setUint32(pos, n, true);
  }
  for (const [pos, n] of [
    [20, 1],
    [22, 2],
    [32, 4],
    [34, 16],
  ])
    header.setUint16(pos, n, true);
  return new Blob([header, samples], { type: "audio/wav" });
}
