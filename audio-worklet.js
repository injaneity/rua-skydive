class MonoPCM extends AudioWorkletProcessor {
  constructor() {
    super();
    if (sampleRate !== 16000) throw Error('Expected a 16 kHz AudioContext');
    this.buffer = new Int16Array(320);
    this.offset = 0;
    this.port.onmessage = () => { this.offset = 0; };
  }

  process(inputs) {
    const channel = inputs[0][0];
    if (!channel) return true;
    for (const sample of channel) {
      this.buffer[this.offset++] = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)));
      if (this.offset === 320) {
        this.port.postMessage({pcm:this.buffer.buffer, time:currentTime}, [this.buffer.buffer]);
        this.buffer = new Int16Array(320);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm16', MonoPCM);
