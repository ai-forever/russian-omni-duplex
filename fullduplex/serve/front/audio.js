// The input AudioContext resamples the microphone to 16 kHz.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(1280);
    this.index = 0;
    this.port.onmessage = () => {
      if (this.index) this.port.postMessage(this.frame.slice(0, this.index));
      this.port.postMessage(null);
      this.index = 0;
      this.closed = true;
    };
  }
  process(inputs) {
    if (this.closed) return false;
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const value of samples) {
      this.frame[this.index++] = Math.max(-32768, Math.min(32767, value * 32768));
      if (this.index === this.frame.length) {
        this.port.postMessage(this.frame);
        this.index = 0;
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
