/**
 * weights.ts — reads the weights bench/utmos/export.py writes:
 * manifest.json (tensor names, shapes, byte offsets) and weights.bin
 * (little-endian float32, row-major, concatenated).
 */

import { closeSync, existsSync, openSync, readFileSync, readSync } from 'node:fs';
import { join } from 'node:path';

export const FORMAT = 'utmos22-strong-f32';

interface Entry {
  name: string;
  shape: number[];
  offset: number;
}

/** Look up a tensor by name; throws unless its shape is exactly `shape`. */
export type Weights = (name: string, shape: readonly number[]) => Float32Array;

function parseManifest(text: string): Entry[] {
  const m: unknown = JSON.parse(text);
  if (typeof m !== 'object' || m === null || !('format' in m) || m.format !== FORMAT || !('tensors' in m) || !Array.isArray(m.tensors)) {
    throw new Error(`manifest.json is not a ${FORMAT} manifest`);
  }
  return m.tensors.map((t: unknown): Entry => {
    if (
      typeof t !== 'object' || t === null ||
      !('name' in t) || typeof t.name !== 'string' ||
      !('offset' in t) || typeof t.offset !== 'number' ||
      !('shape' in t) || !Array.isArray(t.shape) || !t.shape.every((d: unknown) => typeof d === 'number')
    ) {
      throw new Error('manifest.json has a malformed tensor entry');
    }
    return { name: t.name, shape: t.shape, offset: t.offset };
  });
}

export function readWeights(dir: string): Weights {
  const manifest = join(dir, 'manifest.json');
  if (!existsSync(manifest)) {
    throw new Error(`no UTMOS weights in ${dir}; create them with: node --experimental-strip-types bench/utmos/fetch.ts`);
  }
  const entries = new Map(parseManifest(readFileSync(manifest, 'utf8')).map((e) => [e.name, e]));
  // Read straight into a Float32Array's buffer so every tensor view is aligned.
  const fd = openSync(join(dir, 'weights.bin'), 'r');
  let data: Float32Array;
  try {
    let total = 0;
    for (const e of entries.values()) total = Math.max(total, e.offset + 4 * e.shape.reduce((a, b) => a * b, 1));
    data = new Float32Array(total / 4);
    const bytes = new Uint8Array(data.buffer);
    for (let pos = 0; pos < total; ) {
      const n = readSync(fd, bytes, pos, Math.min(total - pos, 1 << 30), pos);
      if (n === 0) throw new Error('weights.bin is shorter than its manifest');
      pos += n;
    }
  } finally {
    closeSync(fd);
  }
  return (name, shape) => {
    const e = entries.get(name);
    if (!e) throw new Error(`UTMOS weights: missing tensor ${name}`);
    if (e.shape.length !== shape.length || e.shape.some((d, i) => d !== shape[i])) {
      throw new Error(`UTMOS weights: ${name} has shape [${e.shape}], expected [${shape}]`);
    }
    return data.subarray(e.offset / 4, e.offset / 4 + shape.reduce((a, b) => a * b, 1));
  };
}
