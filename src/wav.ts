/**
 * wav.ts — minimal RIFF/WAVE reader and writer (no Node Buffer; works on
 * ArrayBuffer / Uint8Array in Node and browsers).
 *
 * Reads: integer PCM 8/16/24/32-bit, IEEE float 32/64-bit, and
 * WAVE_FORMAT_EXTENSIBLE wrapping either. Writes: 16-bit PCM or 32-bit float.
 * Spec: Microsoft/IBM "Multimedia Programming Interface and Data
 * Specifications 1.0" (1991) and the WAVE_FORMAT_EXTENSIBLE addendum.
 */

export interface WavData {
  sampleRate: number;
  /** One Float32Array per channel, samples in [-1, 1]. */
  channels: Float32Array[];
}

export type WavEncoding = 'pcm16' | 'float32';

function fourCC(v: DataView, off: number): string {
  return String.fromCharCode(v.getUint8(off), v.getUint8(off + 1), v.getUint8(off + 2), v.getUint8(off + 3));
}

export function decodeWav(input: ArrayBuffer | Uint8Array): WavData {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 12 || fourCC(v, 0) !== 'RIFF' || fourCC(v, 8) !== 'WAVE') {
    throw new Error('Not a RIFF/WAVE file');
  }
  let off = 12;
  let format = -1;
  let numCh = 0;
  let sampleRate = 0;
  let bits = 0;
  let dataOff = -1;
  let dataLen = 0;
  while (off + 8 <= bytes.byteLength) {
    const id = fourCC(v, off);
    const size = v.getUint32(off + 4, true);
    const body = off + 8;
    if (id === 'fmt ') {
      format = v.getUint16(body, true);
      numCh = v.getUint16(body + 2, true);
      sampleRate = v.getUint32(body + 4, true);
      bits = v.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 40) {
        format = v.getUint16(body + 24, true); // first two bytes of the SubFormat GUID
      }
    } else if (id === 'data') {
      dataOff = body;
      dataLen = Math.min(size, bytes.byteLength - body);
      break;
    }
    off = body + size + (size & 1);
  }
  if (format < 0 || dataOff < 0) throw new Error('WAV is missing fmt or data chunk');
  if (format !== 1 && format !== 3) throw new Error(`Unsupported WAV format tag ${format}`);
  const bps = bits / 8;
  const frameBytes = bps * numCh;
  const nFrames = Math.floor(dataLen / frameBytes);
  const channels: Float32Array[] = [];
  for (let c = 0; c < numCh; c++) channels.push(new Float32Array(nFrames));
  for (let i = 0; i < nFrames; i++) {
    for (let c = 0; c < numCh; c++) {
      const p = dataOff + i * frameBytes + c * bps;
      let s: number;
      if (format === 3) {
        if (bits === 32) s = v.getFloat32(p, true);
        else if (bits === 64) s = v.getFloat64(p, true);
        else throw new Error(`Unsupported float bit depth ${bits}`);
      } else if (bits === 8) {
        s = (v.getUint8(p) - 128) / 128;
      } else if (bits === 16) {
        s = v.getInt16(p, true) / 32768;
      } else if (bits === 24) {
        let w = v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getUint8(p + 2) << 16);
        if (w & 0x800000) w -= 0x1000000;
        s = w / 8388608;
      } else if (bits === 32) {
        s = v.getInt32(p, true) / 2147483648;
      } else {
        throw new Error(`Unsupported PCM bit depth ${bits}`);
      }
      channels[c][i] = s;
    }
  }
  return { sampleRate, channels };
}

/** Average all channels to one. */
export function toMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return new Float32Array(channels[0]);
  const n = channels[0].length;
  const out = new Float32Array(n);
  for (const ch of channels) for (let i = 0; i < n; i++) out[i] += ch[i];
  const s = 1 / channels.length;
  for (let i = 0; i < n; i++) out[i] *= s;
  return out;
}

export function encodeWav(
  channels: Float32Array | Float32Array[],
  sampleRate: number,
  encoding: WavEncoding = 'pcm16',
): Uint8Array {
  const chs = channels instanceof Float32Array ? [channels] : channels;
  const numCh = chs.length;
  const n = numCh > 0 ? chs[0].length : 0;
  const bps = encoding === 'pcm16' ? 2 : 4;
  const dataLen = n * numCh * bps;
  const out = new Uint8Array(44 + dataLen);
  const v = new DataView(out.buffer);
  const writeStr = (off: number, s: string): void => {
    for (let i = 0; i < 4; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  v.setUint32(4, 36 + dataLen, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, encoding === 'pcm16' ? 1 : 3, true);
  v.setUint16(22, numCh, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * numCh * bps, true);
  v.setUint16(32, numCh * bps, true);
  v.setUint16(34, bps * 8, true);
  writeStr(36, 'data');
  v.setUint32(40, dataLen, true);
  let p = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < numCh; c++) {
      const s = chs[c][i];
      if (encoding === 'pcm16') {
        const cl = Math.max(-1, Math.min(1, Number.isFinite(s) ? s : 0));
        v.setInt16(p, Math.round(cl < 0 ? cl * 32768 : cl * 32767), true);
        p += 2;
      } else {
        v.setFloat32(p, s, true);
        p += 4;
      }
    }
  }
  return out;
}
