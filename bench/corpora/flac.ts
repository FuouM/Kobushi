/**
 * bench/corpora/flac.ts — minimal FLAC decoder for the benchmark corpora
 * (VCTK 0.92 ships FLAC only). Handles every subframe type (constant,
 * verbatim, fixed, LPC), Rice / Rice2 residuals with escapes, wasted bits and
 * the stereo decorrelation modes. The decoded samples are checked against the
 * STREAMINFO MD5 when the encoder stored one. Frame CRCs are not checked.
 *
 * Format: https://www.rfc-editor.org/rfc/rfc9639 (FLAC, 2024).
 */

import { createHash } from 'node:crypto';

class Bits {
  private readonly buf: Uint8Array;
  pos = 0; // in bits

  constructor(buf: Uint8Array, bytePos: number) {
    this.buf = buf;
    this.pos = bytePos * 8;
  }

  /** Unsigned read of n ≤ 32 bits. */
  u(n: number): number {
    let v = 0;
    for (let i = 0; i < n; i++) {
      const byte = this.buf[this.pos >> 3];
      v = v * 2 + ((byte >> (7 - (this.pos & 7))) & 1);
      this.pos++;
    }
    return v;
  }

  /** Two's-complement read of n bits. */
  s(n: number): number {
    if (n === 0) return 0;
    const v = this.u(n);
    return v >= 2 ** (n - 1) ? v - 2 ** n : v;
  }

  /** Count of 0 bits before the next 1 bit (which is consumed). */
  unary(): number {
    let n = 0;
    while (true) {
      const byte = this.buf[this.pos >> 3];
      // fast path: skip a whole zero byte when aligned
      if ((this.pos & 7) === 0 && byte === 0) {
        n += 8;
        this.pos += 8;
        continue;
      }
      const bit = (byte >> (7 - (this.pos & 7))) & 1;
      this.pos++;
      if (bit) return n;
      n++;
    }
  }

  align(): void {
    this.pos = (this.pos + 7) & ~7;
  }

  get byte(): number {
    return this.pos >> 3;
  }
}

export interface FlacAudio {
  sampleRate: number;
  bitsPerSample: number;
  /** Per channel, scaled to [-1, 1). */
  channels: Float32Array[];
}

const FIXED: number[][] = [[], [1], [2, -1], [3, -3, 1], [4, -6, 4, -1]];

function residual(b: Bits, out: Int32Array | Float64Array, blockSize: number, order: number): void {
  const method = b.u(2);
  if (method > 1) throw new Error(`FLAC: reserved residual coding ${method}`);
  const paramBits = method === 0 ? 4 : 5;
  const escape = method === 0 ? 15 : 31;
  const partOrder = b.u(4);
  const parts = 1 << partOrder;
  let i = order;
  for (let p = 0; p < parts; p++) {
    const n = (blockSize >> partOrder) - (p === 0 ? order : 0);
    const k = b.u(paramBits);
    if (k === escape) {
      const raw = b.u(5);
      for (let j = 0; j < n; j++) out[i++] = b.s(raw);
      continue;
    }
    for (let j = 0; j < n; j++) {
      const v = b.unary() * 2 ** k + b.u(k);
      out[i++] = v % 2 === 0 ? v / 2 : -(v + 1) / 2;
    }
  }
}

function subframe(b: Bits, blockSize: number, bps: number): Float64Array {
  if (b.u(1) !== 0) throw new Error('FLAC: subframe padding bit set');
  const type = b.u(6);
  let wasted = 0;
  if (b.u(1)) wasted = b.unary() + 1;
  const sbps = bps - wasted;
  const s = new Float64Array(blockSize);
  if (type === 0) {
    s.fill(b.s(sbps));
  } else if (type === 1) {
    for (let i = 0; i < blockSize; i++) s[i] = b.s(sbps);
  } else if (type >= 8 && type <= 12) {
    const order = type - 8;
    for (let i = 0; i < order; i++) s[i] = b.s(sbps);
    residual(b, s, blockSize, order);
    const c = FIXED[order];
    for (let i = order; i < blockSize; i++) {
      let pred = 0;
      for (let j = 0; j < order; j++) pred += c[j] * s[i - 1 - j];
      s[i] += pred;
    }
  } else if (type >= 32) {
    const order = type - 31;
    for (let i = 0; i < order; i++) s[i] = b.s(sbps);
    const precision = b.u(4) + 1;
    if (precision === 16) throw new Error('FLAC: invalid LPC precision');
    const shift = b.s(5);
    const coefs = new Float64Array(order);
    for (let j = 0; j < order; j++) coefs[j] = b.s(precision);
    residual(b, s, blockSize, order);
    const div = 2 ** shift;
    for (let i = order; i < blockSize; i++) {
      let pred = 0;
      for (let j = 0; j < order; j++) pred += coefs[j] * s[i - 1 - j];
      s[i] += Math.floor(pred / div);
    }
  } else {
    throw new Error(`FLAC: reserved subframe type ${type}`);
  }
  if (wasted) for (let i = 0; i < blockSize; i++) s[i] *= 2 ** wasted;
  return s;
}

const SAMPLE_SIZES = [0, 8, 12, 0, 16, 20, 24, 32];
const SAMPLE_RATES = [0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000];

export function decodeFlac(buf: Uint8Array): FlacAudio {
  if (String.fromCharCode(buf[0], buf[1], buf[2], buf[3]) !== 'fLaC') throw new Error('not a FLAC stream');
  let p = 4;
  let sampleRate = 0;
  let channelCount = 0;
  let bps = 0;
  let total = 0;
  let md5 = '';
  while (true) {
    const last = buf[p] & 0x80;
    const type = buf[p] & 0x7f;
    const len = (buf[p + 1] << 16) | (buf[p + 2] << 8) | buf[p + 3];
    if (type === 0) {
      const b = new Bits(buf, p + 4 + 10);
      sampleRate = b.u(20);
      channelCount = b.u(3) + 1;
      bps = b.u(5) + 1;
      total = b.u(36);
      md5 = Buffer.from(buf.subarray(p + 4 + 18, p + 4 + 34)).toString('hex');
    }
    p += 4 + len;
    if (last) break;
  }
  const pcm = Array.from({ length: channelCount }, () => new Float64Array(total));
  let written = 0;
  const b = new Bits(buf, p);
  while (b.byte + 2 < buf.length && written < total) {
    if (b.u(14) !== 0b11111111111110) throw new Error(`FLAC: lost frame sync at byte ${b.byte}`);
    b.u(2); // reserved + blocking strategy
    const bsCode = b.u(4);
    const srCode = b.u(4);
    const chCode = b.u(4);
    const ssCode = b.u(3);
    b.u(1);
    // UTF-8-style coded frame / sample number
    const first = b.u(8);
    let extra = 0;
    for (let m = 0x80; first & m; m >>= 1) extra++;
    for (let k = 1; k < extra; k++) b.u(8);
    let blockSize: number;
    if (bsCode === 1) blockSize = 192;
    else if (bsCode >= 2 && bsCode <= 5) blockSize = 576 << (bsCode - 2);
    else if (bsCode === 6) blockSize = b.u(8) + 1;
    else if (bsCode === 7) blockSize = b.u(16) + 1;
    else if (bsCode >= 8) blockSize = 256 << (bsCode - 8);
    else throw new Error('FLAC: reserved block size');
    if (srCode === 12) b.u(8);
    else if (srCode === 13 || srCode === 14) b.u(16);
    else if (srCode === 15) throw new Error('FLAC: invalid sample rate code');
    else if (srCode !== 0 && SAMPLE_RATES[srCode] !== sampleRate) throw new Error('FLAC: sample rate changes mid-stream');
    b.u(8); // header CRC-8
    const fbps = ssCode === 0 ? bps : SAMPLE_SIZES[ssCode];
    const n = Math.min(blockSize, total - written);
    if (chCode < 8) {
      for (let c = 0; c <= chCode; c++) pcm[c].set(subframe(b, blockSize, fbps).subarray(0, n), written);
    } else {
      const a = subframe(b, blockSize, fbps + (chCode === 9 ? 1 : 0));
      const d = subframe(b, blockSize, fbps + (chCode === 9 ? 0 : 1));
      const L = pcm[0];
      const R = pcm[1];
      for (let i = 0; i < n; i++) {
        if (chCode === 8) {
          L[written + i] = a[i];
          R[written + i] = a[i] - d[i];
        } else if (chCode === 9) {
          L[written + i] = a[i] + d[i];
          R[written + i] = d[i];
        } else {
          const mid = a[i] * 2 + (d[i] & 1);
          L[written + i] = (mid + d[i]) / 2;
          R[written + i] = (mid - d[i]) / 2;
        }
      }
    }
    b.align();
    b.u(16); // frame CRC-16
    written += n;
  }
  if (written !== total) throw new Error(`FLAC: decoded ${written} of ${total} samples`);

  if (md5 !== '0'.repeat(32)) {
    const bytesPer = Math.ceil(bps / 8);
    const raw = Buffer.alloc(total * channelCount * bytesPer);
    let o = 0;
    for (let i = 0; i < total; i++) {
      for (let c = 0; c < channelCount; c++) {
        raw.writeIntLE(pcm[c][i], o, bytesPer);
        o += bytesPer;
      }
    }
    if (createHash('md5').update(raw).digest('hex') !== md5) throw new Error('FLAC: MD5 of the decoded audio does not match STREAMINFO');
  }
  const scale = 2 ** (bps - 1);
  return { sampleRate, bitsPerSample: bps, channels: pcm.map((x) => Float32Array.from(x, (v) => v / scale)) };
}
