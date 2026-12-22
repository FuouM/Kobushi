/**
 * onnx-runtime.ts — a small ONNX graph interpreter in plain TypeScript.
 *
 * Runs the bundled models (SwiftF0) without an ONNX Runtime package. It
 * implements the opset-18 operators those graphs use, on CPU, one node after
 * another in graph order (ONNX requires topological order). Not a general
 * runtime: unsupported operators throw.
 *
 * Tensors: float32, float64 and integer (int32/int64) values all live in
 * Float64Array (integers exact up to 2^53; float32 results are not rounded to
 * single precision, so outputs differ from ONNX Runtime's in the last bits),
 * booleans in Uint8Array. Integer Div truncates.
 */

import { RowSum, withArena } from './wasm/signal.ts';
import { readOnnx, type OnnxAttribute, type OnnxGraph, type OnnxNode, type OnnxTensor } from './onnx-proto.ts';

export type DType = 'f32' | 'f64' | 'i64' | 'bool';

export interface Tensor {
  type: DType;
  dims: number[];
  data: Float64Array | Uint8Array;
}

const sizeOf = (dims: readonly number[]) => dims.reduce((a, d) => a * d, 1);

export function tensor(type: DType, dims: number[], data?: ArrayLike<number>): Tensor {
  const n = sizeOf(dims);
  const arr = type === 'bool' ? new Uint8Array(n) : new Float64Array(n);
  if (data) arr.set(data);
  return { type, dims, data: arr };
}

function fromOnnx(t: OnnxTensor): Tensor {
  const d = t.data;
  if (t.dataType === 1 || t.dataType === 10) return tensor('f32', t.dims, d as Float32Array);
  if (t.dataType === 11) return tensor('f64', t.dims, d as Float64Array);
  if (t.dataType === 9) return tensor('bool', t.dims, Array.from(d as ArrayLike<number | bigint>, Number));
  return tensor('i64', t.dims, Array.from(d as ArrayLike<number | bigint>, Number));
}

const ONNX_TYPES: Record<number, DType> = { 1: 'f32', 6: 'i64', 7: 'i64', 9: 'bool', 10: 'f32', 11: 'f64' };

// ── helpers ──

function strides(dims: readonly number[]): number[] {
  const s = new Array<number>(dims.length);
  let acc = 1;
  for (let i = dims.length - 1; i >= 0; i--) {
    s[i] = acc;
    acc *= dims[i];
  }
  return s;
}

const normAxis = (axis: number, rank: number) => (axis < 0 ? axis + rank : axis);

function broadcastDims(a: readonly number[], b: readonly number[]): number[] {
  const r = Math.max(a.length, b.length);
  const out: number[] = [];
  for (let i = 0; i < r; i++) {
    const x = a[a.length - r + i] ?? 1;
    const y = b[b.length - r + i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new Error(`cannot broadcast [${a}] with [${b}]`);
    out.push(x === 1 ? y : x);
  }
  return out;
}

/** For each output index, the flat index into a tensor of `dims` broadcast to `out`. */
function broadcastIndex(dims: readonly number[], out: readonly number[]): Int32Array {
  const n = sizeOf(out);
  const idx = new Int32Array(n);
  const r = out.length;
  const s = strides(dims);
  const pad = r - dims.length;
  const counter = new Array<number>(r).fill(0);
  for (let i = 0; i < n; i++) {
    let flat = 0;
    for (let k = pad; k < r; k++) if (dims[k - pad] !== 1) flat += counter[k] * s[k - pad];
    idx[i] = flat;
    for (let k = r - 1; k >= 0; k--) {
      if (++counter[k] < out[k]) break;
      counter[k] = 0;
    }
  }
  return idx;
}

function elementwise(inputs: Tensor[], type: DType, f: (...v: number[]) => number): Tensor {
  let dims: number[] = inputs[0].dims;
  for (const t of inputs.slice(1)) dims = broadcastDims(dims, t.dims);
  const out = tensor(type, dims);
  const n = out.data.length;
  const same = inputs.every((t) => t.dims.length === dims.length && t.dims.every((d, i) => d === dims[i]));
  if (same) {
    const ds = inputs.map((t) => t.data);
    if (ds.length === 1) for (let i = 0; i < n; i++) out.data[i] = f(ds[0][i]);
    else if (ds.length === 2) for (let i = 0; i < n; i++) out.data[i] = f(ds[0][i], ds[1][i]);
    else for (let i = 0; i < n; i++) out.data[i] = f(...ds.map((d) => d[i]));
    return out;
  }
  const maps = inputs.map((t) => (t.data.length === 1 ? null : broadcastIndex(t.dims, dims)));
  const vals = new Array<number>(inputs.length);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < inputs.length; k++) vals[k] = inputs[k].data[maps[k] ? maps[k]![i] : 0];
    out.data[i] = f(...vals);
  }
  return out;
}

const isSuffix = (tail: readonly number[], dims: readonly number[]) => tail.every((d, i) => d === dims[dims.length - tail.length + i]);

/**
 * Add / Sub / Mul on float or int tensors: the same values as `elementwise`,
 * with one tight loop per operator instead of a callback per element.
 */
function arith(op: 'add' | 'sub' | 'mul', a: Tensor, b: Tensor): Tensor {
  const dims = broadcastDims(a.dims, b.dims);
  const out = tensor(a.type, dims);
  const o = out.data as Float64Array;
  const x = a.data as Float64Array;
  const y = b.data as Float64Array;
  const n = o.length;
  if (x.length === n && y.length === n) {
    if (op === 'add') for (let i = 0; i < n; i++) o[i] = x[i] + y[i];
    else if (op === 'sub') for (let i = 0; i < n; i++) o[i] = x[i] - y[i];
    else for (let i = 0; i < n; i++) o[i] = x[i] * y[i];
  } else if (x.length === n && y.length === 1) {
    const v = y[0];
    if (op === 'add') for (let i = 0; i < n; i++) o[i] = x[i] + v;
    else if (op === 'sub') for (let i = 0; i < n; i++) o[i] = x[i] - v;
    else for (let i = 0; i < n; i++) o[i] = x[i] * v;
  } else if (x.length === 1 && y.length === n) {
    const v = x[0];
    if (op === 'add') for (let i = 0; i < n; i++) o[i] = v + y[i];
    else if (op === 'sub') for (let i = 0; i < n; i++) o[i] = v - y[i];
    else for (let i = 0; i < n; i++) o[i] = v * y[i];
  } else if (x.length === n && isSuffix(b.dims, dims)) {
    // y repeats over the leading axes.
    const m = y.length;
    for (let r = 0; r < n; r += m) {
      if (op === 'add') for (let i = 0; i < m; i++) o[r + i] = x[r + i] + y[i];
      else if (op === 'sub') for (let i = 0; i < m; i++) o[r + i] = x[r + i] - y[i];
      else for (let i = 0; i < m; i++) o[r + i] = x[r + i] * y[i];
    }
  } else {
    const ia = broadcastIndex(a.dims, dims);
    const ib = broadcastIndex(b.dims, dims);
    if (op === 'add') for (let i = 0; i < n; i++) o[i] = x[ia[i]] + y[ib[i]];
    else if (op === 'sub') for (let i = 0; i < n; i++) o[i] = x[ia[i]] - y[ib[i]];
    else for (let i = 0; i < n; i++) o[i] = x[ia[i]] * y[ib[i]];
  }
  return out;
}

const ints = (t: Tensor) => Array.from(t.data, (v) => Math.round(v));

function attr(node: OnnxNode, name: string): OnnxAttribute | undefined {
  return node.attributes.find((a) => a.name === name);
}
const attrInt = (node: OnnxNode, name: string, def: number) => {
  const a = attr(node, name);
  return a?.i !== undefined ? Number(a.i) : def;
};
const attrInts = (node: OnnxNode, name: string): number[] | undefined => attr(node, name)?.ints?.map(Number);

// ── operators ──

function matmul(a: Tensor, b: Tensor): Tensor {
  const A = a.dims.length === 1 ? [1, a.dims[0]] : a.dims;
  const B = b.dims.length === 1 ? [b.dims[0], 1] : b.dims;
  const M = A[A.length - 2];
  const K = A[A.length - 1];
  const N = B[B.length - 1];
  if (B[B.length - 2] !== K) throw new Error(`MatMul: [${a.dims}] x [${b.dims}]`);
  const batch = broadcastDims(A.slice(0, -2), B.slice(0, -2));
  const nb = sizeOf(batch);
  const out = tensor(a.type, [...batch, M, N]);
  const ia = broadcastIndex(A.slice(0, -2), batch);
  const ib = broadcastIndex(B.slice(0, -2), batch);
  const ad = a.data as Float64Array;
  const bd = b.data as Float64Array;
  const od = out.data as Float64Array;
  const done = withArena((m) => {
    // The loop below, one output row per kernel call.
    const right = m.f64(m.k ? bd.length + 8 : 0);
    const row = m.f64(m.k ? N + 8 : 0);
    const sum = RowSum.create(m, K);
    if (!sum) return false;
    right.data.set(bd);
    for (let p = 0; p < nb; p++) {
      for (let i = 0; i < M; i++) {
        sum.clear();
        for (let k = 0; k < K; k++) {
          const v = ad[ia[p] * M * K + i * K + k];
          if (v !== 0) sum.add(v, right, (ib[p] * K + k) * N);
        }
        sum.run(row, N, 0);
        od.set(row.data.subarray(0, N), (p * M + i) * N);
      }
    }
    return true;
  });
  if (!done) {
    const row = new Float64Array(N);
    for (let p = 0; p < nb; p++) {
      const ao = ia[p] * M * K;
      const bo = ib[p] * K * N;
      const oo = p * M * N;
      for (let i = 0; i < M; i++) {
        row.fill(0);
        for (let k = 0; k < K; k++) {
          const v = ad[ao + i * K + k];
          if (v === 0) continue;
          const bk = bo + k * N;
          for (let j = 0; j < N; j++) row[j] += v * bd[bk + j];
        }
        od.set(row, oo + i * N);
      }
    }
  }
  if (a.dims.length === 1 || b.dims.length === 1) {
    out.dims = [...batch, ...(a.dims.length === 1 ? [] : [M]), ...(b.dims.length === 1 ? [] : [N])];
  }
  return out;
}

/** N-d convolution (1-d and 2-d used), group = 1. */
function conv(node: OnnxNode, x: Tensor, w: Tensor, bias?: Tensor): Tensor {
  if (attrInt(node, 'group', 1) !== 1) throw new Error('Conv: only group = 1');
  const sp = x.dims.length - 2;
  const [Nb, C] = x.dims;
  const Mo = w.dims[0];
  const ks = w.dims.slice(2);
  const pads = attrInts(node, 'pads') ?? new Array(2 * sp).fill(0);
  const str = attrInts(node, 'strides') ?? new Array(sp).fill(1);
  const dil = attrInts(node, 'dilations') ?? new Array(sp).fill(1);
  const inS = x.dims.slice(2);
  const outS = inS.map((n, i) => Math.floor((n + pads[i] + pads[i + sp] - dil[i] * (ks[i] - 1) - 1) / str[i]) + 1);
  const out = tensor(x.type, [Nb, Mo, ...outS]);
  // Treat 1-d as 2-d with a unit second axis.
  const H = inS[0];
  const W = sp === 2 ? inS[1] : 1;
  const KH = ks[0];
  const KW = sp === 2 ? ks[1] : 1;
  const OH = outS[0];
  const OW = sp === 2 ? outS[1] : 1;
  const [ph, pw] = [pads[0], sp === 2 ? pads[1] : 0];
  const [sh, sw] = [str[0], sp === 2 ? str[1] : 1];
  const [dh, dw] = [dil[0], sp === 2 ? dil[1] : 1];
  const xd = x.data as Float64Array;
  const wd = w.data as Float64Array;
  const od = out.data as Float64Array;
  const bd = bias?.data as Float64Array | undefined;
  if (sw === 1 && convRows()) return out;
  const acc = new Float64Array(OH * OW);
  for (let n = 0; n < Nb; n++) {
    for (let m = 0; m < Mo; m++) {
      const b0 = bd ? bd[m] : 0;
      acc.fill(b0);
      for (let c = 0; c < C; c++) {
        const xo = (n * C + c) * H * W;
        for (let kh = 0; kh < KH; kh++) {
          // Output rows whose input row ih = oh·sh − ph + kh·dh lies inside [0, H).
          const offH = kh * dh - ph;
          const ohLo = Math.max(0, Math.ceil(-offH / sh));
          const ohHi = Math.min(OH, Math.floor((H - 1 - offH) / sh) + 1);
          for (let kw = 0; kw < KW; kw++) {
            const wv = wd[((m * C + c) * KH + kh) * KW + kw];
            if (wv === 0) continue;
            const offW = kw * dw - pw;
            const owLo = Math.max(0, Math.ceil(-offW / sw));
            const owHi = Math.min(OW, Math.floor((W - 1 - offW) / sw) + 1);
            if (owHi <= owLo) continue;
            for (let oh = ohLo; oh < ohHi; oh++) {
              const xr = xo + (oh * sh + offH) * W + offW;
              const ar = oh * OW;
              for (let ow = owLo; ow < owHi; ow++) acc[ar + ow] += wv * xd[xr + ow * sw];
            }
          }
        }
      }
      od.set(acc, (n * Mo + m) * OH * OW);
    }
  }
  return out;

  /**
   * The same sums in the same order with the WebAssembly kernel, one output
   * row at a time (needs unit column stride). Each input row is padded with
   * the zeros the convolution reads past its ends. False without WebAssembly.
   */
  function convRows(): boolean {
    return withArena((m) => {
      const stride = Math.max(pw + W, OW + (KW - 1) * dw) + 8;
      const padded = m.f64(m.k ? C * H * stride : 0);
      const row = m.f64(m.k ? OW + 8 : 0);
      const sum = RowSum.create(m, C * KH * KW);
      if (!sum) return false;
      for (let n = 0; n < Nb; n++) {
        for (let r = 0; r < C * H; r++) {
          const from = (n * C * H + r) * W;
          padded.data.set(xd.subarray(from, from + W), r * stride + pw);
        }
        for (let c = 0; c < Mo; c++) {
          for (let oh = 0; oh < OH; oh++) {
            sum.clear();
            for (let i = 0; i < C; i++) {
              for (let kh = 0; kh < KH; kh++) {
                const ih = oh * sh + kh * dh - ph;
                if (ih < 0 || ih >= H) continue;
                for (let kw = 0; kw < KW; kw++) {
                  const wv = wd[((c * C + i) * KH + kh) * KW + kw];
                  if (wv !== 0) sum.add(wv, padded, (i * H + ih) * stride + kw * dw);
                }
              }
            }
            sum.run(row, OW, bd ? bd[c] : 0);
            od.set(row.data.subarray(0, OW), ((n * Mo + c) * OH + oh) * OW);
          }
        }
      }
      return true;
    });
  }
}

function transpose(x: Tensor, perm: number[]): Tensor {
  const r = x.dims.length;
  const outDims = perm.map((p) => x.dims[p]);
  const out = tensor(x.type, outDims);
  const s = strides(x.dims);
  const ps = perm.map((p) => s[p]);
  const n = out.data.length;
  const counter = new Array<number>(r).fill(0);
  for (let i = 0; i < n; i++) {
    let src = 0;
    for (let k = 0; k < r; k++) src += counter[k] * ps[k];
    out.data[i] = x.data[src];
    for (let k = r - 1; k >= 0; k--) {
      if (++counter[k] < outDims[k]) break;
      counter[k] = 0;
    }
  }
  return out;
}

/** Copy the box `start`..`start+outDims` (with `step`) of x; also used by Pad. */
function gatherBox(x: Tensor, outDims: number[], start: number[], step: number[], fill = 0): Tensor {
  const r = x.dims.length;
  const out = tensor(x.type, outDims);
  const s = strides(x.dims);
  const n = out.data.length;
  if (n === 0) return out;
  const counter = new Array<number>(r).fill(0);
  // One run along the last axis at a time.
  const last = r - 1;
  const run = r ? outDims[last] : 1;
  for (let i = 0; i < n; i += run) {
    let src = 0;
    let inside = true;
    for (let k = 0; k < last; k++) {
      const c = start[k] + counter[k] * step[k];
      if (c < 0 || c >= x.dims[k]) {
        inside = false;
        break;
      }
      src += c * s[k];
    }
    for (let j = 0; j < run; j++) {
      const c = r ? start[last] + j * step[last] : 0;
      out.data[i + j] = inside && c >= 0 && (r === 0 || c < x.dims[last]) ? x.data[src + c] : fill;
    }
    for (let k = last - 1; k >= 0; k--) {
      if (++counter[k] < outDims[k]) break;
      counter[k] = 0;
    }
  }
  return out;
}

function slice(x: Tensor, startsT: Tensor, endsT: Tensor, axesT?: Tensor, stepsT?: Tensor): Tensor {
  const r = x.dims.length;
  const starts = ints(startsT);
  const ends = Array.from(endsT.data);
  const axes = axesT ? ints(axesT).map((a) => normAxis(a, r)) : starts.map((_, i) => i);
  const steps = stepsT ? ints(stepsT) : starts.map(() => 1);
  const start = new Array<number>(r).fill(0);
  const step = new Array<number>(r).fill(1);
  const outDims = [...x.dims];
  axes.forEach((ax, i) => {
    const dim = x.dims[ax];
    const st = steps[i];
    let a = starts[i];
    let b = ends[i];
    if (a < 0) a += dim;
    if (b < 0) b += dim;
    if (st > 0) {
      a = Math.min(Math.max(a, 0), dim);
      b = Math.min(Math.max(b, 0), dim);
      outDims[ax] = Math.max(0, Math.ceil((b - a) / st));
    } else {
      a = Math.min(Math.max(a, -1), dim - 1);
      b = Math.min(Math.max(b, -1), dim - 1);
      outDims[ax] = Math.max(0, Math.ceil((b - a) / st));
    }
    start[ax] = a;
    step[ax] = st;
  });
  return gatherBox(x, outDims, start, step);
}

function pad(node: OnnxNode, x: Tensor, padsT: Tensor, valueT?: Tensor, axesT?: Tensor): Tensor {
  const mode = attr(node, 'mode')?.s ?? 'constant';
  if (mode !== 'constant') throw new Error(`Pad: mode ${mode}`);
  const r = x.dims.length;
  const p = ints(padsT);
  const axes = axesT ? ints(axesT).map((a) => normAxis(a, r)) : x.dims.map((_, i) => i);
  const before = new Array<number>(r).fill(0);
  const after = new Array<number>(r).fill(0);
  axes.forEach((ax, i) => {
    before[ax] = p[i];
    after[ax] = p[i + axes.length];
  });
  const outDims = x.dims.map((d, i) => d + before[i] + after[i]);
  return gatherBox(
    x,
    outDims,
    before.map((b) => -b),
    outDims.map(() => 1),
    valueT && valueT.data.length ? valueT.data[0] : 0,
  );
}

function concat(inputs: Tensor[], axisAttr: number): Tensor {
  const r = inputs[0].dims.length;
  const axis = normAxis(axisAttr, r);
  const outDims = [...inputs[0].dims];
  outDims[axis] = inputs.reduce((a, t) => a + t.dims[axis], 0);
  const out = tensor(inputs[0].type, outDims);
  const outer = sizeOf(outDims.slice(0, axis));
  const inner = sizeOf(outDims.slice(axis + 1));
  let off = 0;
  for (const t of inputs) {
    const len = t.dims[axis] * inner;
    for (let o = 0; o < outer; o++) {
      out.data.set(t.data.subarray(o * len, (o + 1) * len), o * outDims[axis] * inner + off);
    }
    off += len;
  }
  return out;
}

function gather(x: Tensor, idxT: Tensor, axisAttr: number): Tensor {
  const axis = normAxis(axisAttr, x.dims.length);
  const outer = sizeOf(x.dims.slice(0, axis));
  const inner = sizeOf(x.dims.slice(axis + 1));
  const dim = x.dims[axis];
  const idx = ints(idxT).map((i) => (i < 0 ? i + dim : i));
  const out = tensor(x.type, [...x.dims.slice(0, axis), ...idxT.dims, ...x.dims.slice(axis + 1)]);
  let o = 0;
  for (let a = 0; a < outer; a++) {
    for (const i of idx) {
      out.data.set(x.data.subarray((a * dim + i) * inner, (a * dim + i + 1) * inner), o);
      o += inner;
    }
  }
  return out;
}

/** GatherElements / ScatterElements share the index walk. */
function elementsWalk(dims: readonly number[], axis: number, idx: Tensor, f: (pos: number, target: number) => void, targetDims: readonly number[]): void {
  const r = dims.length;
  const ts = strides(targetDims);
  const n = idx.data.length;
  const counter = new Array<number>(r).fill(0);
  for (let i = 0; i < n; i++) {
    let target = 0;
    for (let k = 0; k < r; k++) {
      let c = counter[k];
      if (k === axis) {
        c = Math.round(idx.data[i]);
        if (c < 0) c += targetDims[axis];
      }
      target += c * ts[k];
    }
    f(i, target);
    for (let k = r - 1; k >= 0; k--) {
      if (++counter[k] < idx.dims[k]) break;
      counter[k] = 0;
    }
  }
}

function reduce(node: OnnxNode, x: Tensor, axesT: Tensor | undefined, kind: 'sum' | 'mean' | 'max'): Tensor {
  const r = x.dims.length;
  const keep = attrInt(node, 'keepdims', 1) === 1;
  let axes = axesT && axesT.data.length ? ints(axesT).map((a) => normAxis(a, r)) : [];
  if (axes.length === 0) {
    if (attrInt(node, 'noop_with_empty_axes', 0) === 1) return x;
    axes = x.dims.map((_, i) => i);
  }
  const outDimsKeep = x.dims.map((d, i) => (axes.includes(i) ? 1 : d));
  const out = tensor(x.type, outDimsKeep);
  const init = kind === 'max' ? -Infinity : 0;
  out.data.fill(init);
  const map = broadcastIndex(outDimsKeep, x.dims);
  for (let i = 0; i < x.data.length; i++) {
    const o = map[i];
    if (kind === 'max') {
      if (x.data[i] > out.data[o]) out.data[o] = x.data[i];
    } else out.data[o] += x.data[i];
  }
  if (kind === 'mean') {
    const cnt = sizeOf(axes.map((a) => x.dims[a]));
    for (let i = 0; i < out.data.length; i++) out.data[i] /= cnt;
  }
  if (!keep) out.dims = x.dims.filter((_, i) => !axes.includes(i));
  return out;
}

function argmax(node: OnnxNode, x: Tensor): Tensor {
  const r = x.dims.length;
  const axis = normAxis(attrInt(node, 'axis', 0), r);
  const keep = attrInt(node, 'keepdims', 1) === 1;
  const last = attrInt(node, 'select_last_index', 0) === 1;
  const outer = sizeOf(x.dims.slice(0, axis));
  const inner = sizeOf(x.dims.slice(axis + 1));
  const dim = x.dims[axis];
  const outDims = keep ? x.dims.map((d, i) => (i === axis ? 1 : d)) : x.dims.filter((_, i) => i !== axis);
  const out = tensor('i64', outDims);
  for (let o = 0; o < outer; o++) {
    for (let j = 0; j < inner; j++) {
      let best = 0;
      let bv = -Infinity;
      for (let k = 0; k < dim; k++) {
        const v = x.data[(o * dim + k) * inner + j];
        if (v > bv || (last && v === bv)) {
          bv = v;
          best = k;
        }
      }
      out.data[o * inner + j] = best;
    }
  }
  return out;
}

function softmax(node: OnnxNode, x: Tensor): Tensor {
  const axis = normAxis(attrInt(node, 'axis', -1), x.dims.length);
  const outer = sizeOf(x.dims.slice(0, axis));
  const inner = sizeOf(x.dims.slice(axis + 1));
  const dim = x.dims[axis];
  const out = tensor(x.type, [...x.dims]);
  for (let o = 0; o < outer; o++) {
    for (let j = 0; j < inner; j++) {
      let mx = -Infinity;
      for (let k = 0; k < dim; k++) mx = Math.max(mx, x.data[(o * dim + k) * inner + j]);
      let sum = 0;
      for (let k = 0; k < dim; k++) sum += Math.exp(x.data[(o * dim + k) * inner + j] - mx);
      for (let k = 0; k < dim; k++) {
        const i = (o * dim + k) * inner + j;
        out.data[i] = Math.exp(x.data[i] - mx) / sum;
      }
    }
  }
  return out;
}

function reshape(x: Tensor, shapeT: Tensor): Tensor {
  const shape = ints(shapeT).map((d, i) => (d === 0 ? x.dims[i] : d));
  const known = shape.reduce((a, d) => (d === -1 ? a : a * d), 1);
  const dims = shape.map((d) => (d === -1 ? x.data.length / known : d));
  return { type: x.type, dims, data: x.data };
}

function runNode(node: OnnxNode, ins: (Tensor | undefined)[]): Tensor[] {
  const x = ins[0]!;
  const unary = (f: (v: number) => number) => [elementwise([x], x.type, f)];
  const isInt = x?.type === 'i64';
  switch (node.opType) {
    case 'Add':
      return [arith('add', x, ins[1]!)];
    case 'Sub':
      return [arith('sub', x, ins[1]!)];
    case 'Mul':
      return [arith('mul', x, ins[1]!)];
    case 'Div':
      return [elementwise([x, ins[1]!], x.type, isInt ? (a, b) => Math.trunc(a / b) : (a, b) => a / b)];
    case 'Max':
      return [elementwise(ins as Tensor[], x.type, Math.max)];
    case 'GreaterOrEqual':
      return [elementwise([x, ins[1]!], 'bool', (a, b) => (a >= b ? 1 : 0))];
    case 'LessOrEqual':
      return [elementwise([x, ins[1]!], 'bool', (a, b) => (a <= b ? 1 : 0))];
    case 'And':
      return [elementwise([x, ins[1]!], 'bool', (a, b) => (a && b ? 1 : 0))];
    case 'Where':
      return [elementwise([x, ins[1]!, ins[2]!], ins[1]!.type, (c, a, b) => (c ? a : b))];
    case 'Sin':
      return unary(Math.sin);
    case 'Cos':
      return unary(Math.cos);
    case 'Sqrt':
      return unary(Math.sqrt);
    case 'Log':
      return unary(Math.log);
    case 'Exp':
      return unary(Math.exp);
    case 'Relu': {
      const out = tensor(x.type, x.dims);
      const o = out.data as Float64Array;
      const v = x.data as Float64Array;
      for (let i = 0; i < o.length; i++) o[i] = v[i] > 0 ? v[i] : 0;
      return [out];
    }
    case 'Sigmoid':
      return unary((v) => 1 / (1 + Math.exp(-v)));
    case 'Clip': {
      const lo = ins[1] && ins[1].data.length ? ins[1].data[0] : -Infinity;
      const hi = ins[2] && ins[2].data.length ? ins[2].data[0] : Infinity;
      return unary((v) => Math.min(hi, Math.max(lo, v)));
    }
    case 'Cast': {
      const to = ONNX_TYPES[attrInt(node, 'to', 1)];
      if (!to) throw new Error(`Cast to ${attrInt(node, 'to', 1)}`);
      const f = to === 'i64' ? Math.trunc : to === 'bool' ? (v: number) => (v ? 1 : 0) : (v: number) => v;
      return [elementwise([x], to, f)];
    }
    case 'MatMul':
      return [matmul(x, ins[1]!)];
    case 'Conv':
      return [conv(node, x, ins[1]!, ins[2])];
    case 'Transpose':
      return [transpose(x, attrInts(node, 'perm') ?? x.dims.map((_, i) => x.dims.length - 1 - i))];
    case 'Reshape':
      return [reshape(x, ins[1]!)];
    case 'Unsqueeze': {
      const r = x.dims.length + ins[1]!.data.length;
      const axes = ints(ins[1]!)
        .map((a) => normAxis(a, r))
        .sort((a, b) => a - b);
      const dims = [...x.dims];
      for (const a of axes) dims.splice(a, 0, 1);
      return [{ type: x.type, dims, data: x.data }];
    }
    case 'Squeeze': {
      const axes = ins[1] ? ints(ins[1]).map((a) => normAxis(a, x.dims.length)) : x.dims.flatMap((d, i) => (d === 1 ? [i] : []));
      return [{ type: x.type, dims: x.dims.filter((_, i) => !axes.includes(i)), data: x.data }];
    }
    case 'Shape': {
      const start = normAxis(attrInt(node, 'start', 0), x.dims.length);
      const end = attr(node, 'end') ? normAxis(attrInt(node, 'end', 0), x.dims.length) : x.dims.length;
      const dims = x.dims.slice(start, end);
      return [tensor('i64', [dims.length], dims)];
    }
    case 'ConstantOfShape': {
      const v = attr(node, 'value')?.t;
      const t = v ? fromOnnx(v) : tensor('f32', [1], [0]);
      const out = tensor(t.type, ints(x));
      out.data.fill(t.data[0]);
      return [out];
    }
    case 'Concat':
      return [concat(ins as Tensor[], attrInt(node, 'axis', 0))];
    case 'Slice':
      return [slice(x, ins[1]!, ins[2]!, ins[3], ins[4])];
    case 'Pad':
      return [pad(node, x, ins[1]!, ins[2], ins[3])];
    case 'Gather':
      return [gather(x, ins[1]!, attrInt(node, 'axis', 0))];
    case 'GatherElements': {
      const idx = ins[1]!;
      const axis = normAxis(attrInt(node, 'axis', 0), x.dims.length);
      const out = tensor(x.type, [...idx.dims]);
      elementsWalk(idx.dims, axis, idx, (pos, target) => (out.data[pos] = x.data[target]), x.dims);
      return [out];
    }
    case 'ScatterElements': {
      const red = attr(node, 'reduction')?.s ?? 'none';
      if (red !== 'none') throw new Error(`ScatterElements reduction ${red}`);
      const idx = ins[1]!;
      const upd = ins[2]!;
      const axis = normAxis(attrInt(node, 'axis', 0), x.dims.length);
      const out = tensor(x.type, [...x.dims], x.data);
      elementsWalk(idx.dims, axis, idx, (pos, target) => (out.data[target] = upd.data[pos]), x.dims);
      return [out];
    }
    case 'ArgMax':
      return [argmax(node, x)];
    case 'Softmax':
      return [softmax(node, x)];
    case 'ReduceSum':
      return [reduce(node, x, ins[1], 'sum')];
    case 'ReduceMean':
      return [reduce(node, x, ins[1], 'mean')];
    case 'ReduceMax':
      return [reduce(node, x, ins[1], 'max')];
    default:
      throw new Error(`onnx-runtime: unsupported operator ${node.opType}`);
  }
}

/** A loaded model: run(inputs) evaluates the graph and returns its outputs by name. */
export class OnnxModel {
  private readonly graph: OnnxGraph;
  private readonly constants: Map<string, Tensor>;

  constructor(bytes: Uint8Array) {
    this.graph = readOnnx(bytes);
    for (const op of this.graph.opsets) {
      if ((op.domain === '' || op.domain === 'ai.onnx') && op.version > 18n) {
        throw new Error(`onnx-runtime: opset ${op.version} is newer than the supported 18`);
      }
    }
    this.constants = new Map([...this.graph.initializers].map(([k, t]) => [k, fromOnnx(t)]));
  }

  run(inputs: Record<string, Tensor>): Record<string, Tensor> {
    const values = new Map<string, Tensor>(this.constants);
    for (const [k, v] of Object.entries(inputs)) values.set(k, v);
    for (const node of this.graph.nodes) {
      const ins = node.inputs.map((name) => (name === '' ? undefined : values.get(name)));
      ins.forEach((t, i) => {
        if (t === undefined && node.inputs[i] !== '') throw new Error(`${node.opType}: missing input ${node.inputs[i]}`);
      });
      const outs = runNode(node, ins);
      node.outputs.forEach((name, i) => values.set(name, outs[i]));
    }
    return Object.fromEntries(this.graph.outputs.map((name) => [name, values.get(name)!]));
  }
}
