/**
 * bench/corpora/remote.ts — cache location and partial downloads for the
 * benchmark corpora (Node built-ins only).
 *
 * The corpora ship as multi-GB ZIP archives, but the benchmark needs a few
 * dozen files from each. RemoteZip reads an archive's central directory with
 * HTTP Range requests (ZIP64 included) and then fetches and inflates only the
 * chosen members (node:zlib inflateRawSync), checking each member's size and
 * CRC-32 against the directory. A host without range support is an error.
 *
 * Cache: `--cache <dir>`, else env KOBUSHI_DATASETS, else `.scratch/datasets`;
 * each corpus lives in `<cache>/<corpus>/`.
 */

import { readdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as sleep } from 'node:timers/promises';
import { crc32, inflateRawSync } from 'node:zlib';

/** Zenodo rejects requests that carry no descriptive User-Agent. */
const HEADERS = { 'User-Agent': 'kobushi-bench (+https://github.com/FuouM/Kobushi)' };

const REPO = fileURLToPath(new URL('../../', import.meta.url));

/** Root of the dataset cache: the `--cache` flag, then KOBUSHI_DATASETS, then `.scratch/datasets`. */
export function cacheRoot(flag?: string): string {
  return resolve(flag ?? process.env.KOBUSHI_DATASETS ?? join(REPO, '.scratch', 'datasets'));
}

/** Total size in bytes of every file under `dir` (0 if it does not exist). */
export function dirSize(dir: string): number {
  let total = 0;
  let entries;
  try {
    entries = readdirSync(dir, { withFileTypes: true });
  } catch {
    return 0;
  }
  for (const e of entries) {
    const p = join(dir, e.name);
    total += e.isDirectory() ? dirSize(p) : statSync(p).size;
  }
  return total;
}

export function formatBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  return `${(n / 1e3).toFixed(0)} kB`;
}

/**
 * One range request. A 429 (Zenodo allows 133 requests a minute) is answered
 * by waiting the server's Retry-After and asking again, as the status defines.
 */
async function rangeRequest(url: string, start: number, end: number): Promise<{ res: Response; body: Uint8Array }> {
  while (true) {
    const res = await fetch(url, { headers: { ...HEADERS, Range: `bytes=${start}-${end - 1}` } });
    const body = new Uint8Array(await res.arrayBuffer());
    if (res.status !== 429) return { res, body };
    const wait = Number(res.headers.get('retry-after') ?? NaN);
    if (!Number.isFinite(wait)) throw new Error(`${url}: 429 without Retry-After`);
    await sleep((wait + 1) * 1000);
  }
}

/** Bytes [start, end) of `url`; fails unless the server answers 206 with exactly that range. */
export async function fetchRange(url: string, start: number, end: number): Promise<Uint8Array> {
  const { res, body } = await rangeRequest(url, start, end);
  if (res.status !== 206) throw new Error(`${url}: range request answered ${res.status}, need 206 (no range support?)`);
  if (body.length !== end - start) throw new Error(`${url}: asked for ${end - start} bytes at ${start}, got ${body.length}`);
  return body;
}

/** Total size of `url`, read from the Content-Range of a one-byte range request. */
async function remoteSize(url: string): Promise<number> {
  const { res } = await rangeRequest(url, 0, 1);
  const total = /\/(\d+)$/.exec(res.headers.get('content-range') ?? '')?.[1];
  if (res.status !== 206 || !total) throw new Error(`${url}: no byte-range support (status ${res.status})`);
  return Number(total);
}

export interface ZipEntry {
  name: string;
  method: number;
  compressedSize: number;
  size: number;
  crc: number;
  localHeaderOffset: number;
}

/** Index of the last occurrence of the 4-byte record signature "PK" + a + b, or -1. */
function lastSignature(buf: Uint8Array, a: number, b: number): number {
  for (let i = buf.length - 4; i >= 0; i--) {
    if (buf[i] === 0x50 && buf[i + 1] === 0x4b && buf[i + 2] === a && buf[i + 3] === b) return i;
  }
  return -1;
}

function hasSignature(buf: Uint8Array, at: number, a: number, b: number): boolean {
  return buf[at] === 0x50 && buf[at + 1] === 0x4b && buf[at + 2] === a && buf[at + 3] === b;
}

const MAX32 = 0xffffffff;
const LOCAL_SLACK = 1024;

/** A ZIP archive on an HTTP server with range support. */
export class RemoteZip {
  readonly url: string;
  readonly size: number;
  readonly entries: ZipEntry[];

  private constructor(url: string, size: number, entries: ZipEntry[]) {
    this.url = url;
    this.size = size;
    this.entries = entries;
  }

  /** Read the central directory (two or three range requests). */
  static async open(url: string): Promise<RemoteZip> {
    const size = await remoteSize(url);
    const tailStart = Math.max(0, size - (65536 + 22 + 20));
    const tail = await fetchRange(url, tailStart, size);
    const eocd = lastSignature(tail, 5, 6);
    if (eocd < 0) throw new Error(`${url}: no end-of-central-directory record`);
    const tv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
    let count = tv.getUint16(eocd + 10, true);
    let cdSize = tv.getUint32(eocd + 12, true);
    let cdOffset = tv.getUint32(eocd + 16, true);
    if (count === 0xffff || cdSize === MAX32 || cdOffset === MAX32) {
      const loc = eocd - 20;
      if (loc < 0 || !hasSignature(tail, loc, 6, 7)) throw new Error(`${url}: ZIP64 locator missing`);
      const z64At = Number(tv.getBigUint64(loc + 8, true));
      const z64 = await fetchRange(url, z64At, z64At + 56);
      if (!hasSignature(z64, 0, 6, 6)) throw new Error(`${url}: ZIP64 end record missing`);
      const zv = new DataView(z64.buffer, z64.byteOffset, z64.byteLength);
      count = Number(zv.getBigUint64(32, true));
      cdSize = Number(zv.getBigUint64(40, true));
      cdOffset = Number(zv.getBigUint64(48, true));
    }
    const cd = await fetchRange(url, cdOffset, cdOffset + cdSize);
    const v = new DataView(cd.buffer, cd.byteOffset, cd.byteLength);
    const dec = new TextDecoder();
    const entries: ZipEntry[] = [];
    let p = 0;
    for (let k = 0; k < count; k++) {
      if (!hasSignature(cd, p, 1, 2)) throw new Error(`${url}: bad central directory entry ${k}`);
      const nameLen = v.getUint16(p + 28, true);
      const extraLen = v.getUint16(p + 30, true);
      const commentLen = v.getUint16(p + 32, true);
      const e: ZipEntry = {
        name: dec.decode(cd.subarray(p + 46, p + 46 + nameLen)),
        method: v.getUint16(p + 10, true),
        crc: v.getUint32(p + 16, true),
        compressedSize: v.getUint32(p + 20, true),
        size: v.getUint32(p + 24, true),
        localHeaderOffset: v.getUint32(p + 42, true),
      };
      // ZIP64 extended information: only the fields saturated in the fixed record, in this order
      for (let x = p + 46 + nameLen; x < p + 46 + nameLen + extraLen; ) {
        const id = v.getUint16(x, true);
        const len = v.getUint16(x + 2, true);
        if (id === 1) {
          let q = x + 4;
          for (const key of ['size', 'compressedSize', 'localHeaderOffset'] as const) {
            if (e[key] !== MAX32) continue;
            e[key] = Number(v.getBigUint64(q, true));
            q += 8;
          }
        }
        x += 4 + len;
      }
      entries.push(e);
      p += 46 + nameLen + extraLen + commentLen;
    }
    return new RemoteZip(url, size, entries);
  }

  find(name: string): ZipEntry {
    const e = this.entries.find((x) => x.name === name);
    if (!e) throw new Error(`${this.url}: no member ${name}`);
    return e;
  }

  /**
   * Download and decompress one member; size and CRC-32 are checked. One
   * request covers the local header, assuming its name + extra fields take at
   * most LOCAL_SLACK bytes; a second request fetches the rest when they do not.
   */
  async read(e: ZipEntry): Promise<Uint8Array> {
    const at = e.localHeaderOffset;
    let buf = await fetchRange(this.url, at, Math.min(this.size, at + 30 + LOCAL_SLACK + e.compressedSize));
    if (!hasSignature(buf, 0, 3, 4)) throw new Error(`${this.url}: bad local header for ${e.name}`);
    const hv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const dataStart = 30 + hv.getUint16(26, true) + hv.getUint16(28, true);
    const dataEnd = dataStart + e.compressedSize;
    if (dataEnd > buf.length) {
      const more = await fetchRange(this.url, at + buf.length, at + dataEnd);
      const all = new Uint8Array(dataEnd);
      all.set(buf);
      all.set(more, buf.length);
      buf = all;
    }
    const raw = buf.subarray(dataStart, dataEnd);
    let out: Uint8Array;
    if (e.method === 0) out = raw;
    else if (e.method === 8) out = new Uint8Array(inflateRawSync(raw));
    else throw new Error(`${e.name}: unsupported compression method ${e.method}`);
    if (out.length !== e.size) throw new Error(`${e.name}: inflated to ${out.length} bytes, expected ${e.size}`);
    if (crc32(out) >>> 0 !== e.crc) throw new Error(`${e.name}: CRC mismatch`);
    return out;
  }
}

/** Run `fn` over `items` with at most `limit` in flight; results keep input order. */
export async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0;
  const lanes = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
    }
  });
  await Promise.all(lanes);
  return out;
}
