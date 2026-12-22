/**
 * emit.ts — a very small WebAssembly encoder, so the SIMD kernels can be
 * written in TypeScript and turned into a module at load time. No toolchain,
 * no binary blobs in the repository.
 *
 * Only what the kernels need is covered: one imported memory, i32/f64/v128
 * locals, structured control flow, a handful of scalar ops and the SIMD128
 * f64x2 ops (plus the f32x4 ones bench/utmos's GEMM uses). Encoding follows
 * the WebAssembly core spec 2.0 binary format.
 */

export const I32 = 0x7f;
export const F64 = 0x7c;
export const V128 = 0x7b;
export type ValType = typeof I32 | typeof F64 | typeof V128;

function uleb(n: number, out: number[]): void {
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
}

function sleb(n: number, out: number[]): void {
  for (;;) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      return;
    }
    out.push(b | 0x80);
  }
}

const f64Bytes = (v: number): number[] => Array.from(new Uint8Array(new Float64Array([v]).buffer));

/** Function body builder. Locals are numbered after the parameters. */
export class Body {
  readonly code: number[] = [];
  private readonly extra: ValType[] = [];
  readonly params: ValType[];
  readonly results: ValType[];
  constructor(params: ValType[], results: ValType[] = []) {
    this.params = params;
    this.results = results;
  }

  local(t: ValType): number {
    this.extra.push(t);
    return this.params.length + this.extra.length - 1;
  }

  private op(...b: number[]): this {
    this.code.push(...b);
    return this;
  }
  private simd(op: number): this {
    this.code.push(0xfd);
    uleb(op, this.code);
    return this;
  }
  private mem(align: number, offset: number): this {
    uleb(align, this.code);
    uleb(offset, this.code);
    return this;
  }

  get(i: number) { this.code.push(0x20); uleb(i, this.code); return this; }
  set(i: number) { this.code.push(0x21); uleb(i, this.code); return this; }
  tee(i: number) { this.code.push(0x22); uleb(i, this.code); return this; }
  i32(v: number) { this.code.push(0x41); sleb(v | 0, this.code); return this; }
  f64(v: number) { return this.op(0x44, ...f64Bytes(v)); }
  drop() { return this.op(0x1a); }

  // i32 arithmetic and comparisons
  add() { return this.op(0x6a); }
  sub() { return this.op(0x6b); }
  mul() { return this.op(0x6c); }
  and() { return this.op(0x71); }
  shl() { return this.op(0x74); }
  shrU() { return this.op(0x76); }
  eqz() { return this.op(0x45); }
  ltS() { return this.op(0x48); }
  ltU() { return this.op(0x49); }
  gtS() { return this.op(0x4a); }
  gtU() { return this.op(0x4b); }
  geU() { return this.op(0x4f); }

  // f64 scalar
  f64Add() { return this.op(0xa0); }
  f64Sub() { return this.op(0xa1); }
  f64Mul() { return this.op(0xa2); }
  f64Eq() { return this.op(0x61); }
  f64Neg() { return this.op(0x9a); }
  f64Div() { return this.op(0xa3); }
  f64Min() { return this.op(0xa4); }
  f64Ceil() { return this.op(0x9b); }
  f64Floor() { return this.op(0x9c); }
  f64Gt() { return this.op(0x64); }
  /** Truncate to i32, saturating (NaN → 0). */
  i32TruncSatF64S() { return this.op(0xfc, 0x02); }
  f64ConvertI32S() { return this.op(0xb7); }
  f32DemoteF64() { return this.op(0xb6); }

  // memory
  i32Load(offset = 0) { return this.op(0x28).mem(2, offset); }
  f32LoadPromote(offset = 0) { return this.op(0x2a).mem(2, offset).op(0xbb); }
  f64Load(offset = 0) { return this.op(0x2b).mem(3, offset); }
  f64Store(offset = 0) { return this.op(0x39).mem(3, offset); }
  f32Store(offset = 0) { return this.op(0x38).mem(2, offset); }
  /** Two consecutive f32 as an f64x2. */
  f32x2LoadPromote(offset = 0) { return this.simd(0x5d).mem(2, offset).simd(0x5f); }
  v128Load(offset = 0) { return this.simd(0x00).mem(3, offset); }
  v128Store(offset = 0) { return this.simd(0x0b).mem(3, offset); }
  /** Load one f64 and broadcast it to both lanes. */
  v128Load64Splat(offset = 0) { return this.simd(0x0a).mem(3, offset); }
  /** Load one f32 and broadcast it to all four lanes. */
  v128Load32Splat(offset = 0) { return this.simd(0x09).mem(2, offset); }

  // SIMD
  v128Const(a: number, b: number) { this.simd(0x0c); this.code.push(...f64Bytes(a), ...f64Bytes(b)); return this; }
  /** Swap the f64 lanes: takes the same vector twice, (a, a) → (a.hi, a.lo). */
  swapLanes() { this.simd(0x0d); this.code.push(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7); return this; }
  /** Broadcast lane 0 (lo) or lane 1 (hi) of an f64x2 to both lanes. */
  dupLane(lane: 0 | 1) { this.simd(0x21); this.code.push(lane); return this.splat(); }
  /** (a.lo, b.lo) and (a.hi, b.hi) of the two f64x2 on the stack. */
  zipLo() { this.simd(0x0d); this.code.push(0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23); return this; }
  zipHi() { this.simd(0x0d); this.code.push(8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31); return this; }
  f64Lane(lane: 0 | 1) { this.simd(0x21); this.code.push(lane); return this; }
  i32Lane(lane: 0 | 1) { this.simd(0x1b); this.code.push(lane); return this; }
  vAbs() { return this.simd(0xec); }
  /** f64x2 → i32 in lanes 0 and 1 (truncating, saturating), and back. */
  vTruncU() { return this.simd(0xfd); }
  vConvertU() { return this.simd(0xff); }
  splat() { return this.simd(0x14); }
  vAdd() { return this.simd(0xf0); }
  vSub() { return this.simd(0xf1); }
  vMul() { return this.simd(0xf2); }
  f32x4Add() { return this.simd(0xe4); }
  f32x4Mul() { return this.simd(0xe6); }

  // control flow; `depth` counts enclosing blocks from the innermost (0)
  block(f: () => void) { this.op(0x02, 0x40); f(); return this.op(0x0b); }
  loop(f: () => void) { this.op(0x03, 0x40); f(); return this.op(0x0b); }
  if(f: () => void) { this.op(0x04, 0x40); f(); return this.op(0x0b); }
  call(fn: number) { this.code.push(0x10); uleb(fn, this.code); return this; }
  br(depth: number) { this.code.push(0x0c); uleb(depth, this.code); return this; }
  brIf(depth: number) { this.code.push(0x0d); uleb(depth, this.code); return this; }

  encode(): number[] {
    const out: number[] = [];
    uleb(this.extra.length, out);
    for (const t of this.extra) out.push(1, t);
    out.push(...this.code, 0x0b);
    const sized: number[] = [];
    uleb(out.length, sized);
    return sized.concat(out);
  }
}

function section(id: number, payload: number[]): number[] {
  const out = [id];
  uleb(payload.length, out);
  return out.concat(payload);
}

function name(s: string, out: number[]): void {
  const b = new TextEncoder().encode(s);
  uleb(b.length, out);
  out.push(...b);
}

/** A module that imports `env.memory` and exports the given functions. */
export function encodeModule(funcs: Record<string, Body>): Uint8Array<ArrayBuffer> {
  const names = Object.keys(funcs);
  const bodies = names.map((n) => funcs[n]);
  const types: number[] = [];
  uleb(bodies.length, types);
  for (const b of bodies) {
    types.push(0x60);
    uleb(b.params.length, types);
    types.push(...b.params);
    uleb(b.results.length, types);
    types.push(...b.results);
  }
  const imports: number[] = [1];
  name('env', imports);
  name('memory', imports);
  imports.push(0x02, 0x00, 0x01); // memory, limits {min: 1}
  const fns: number[] = [];
  uleb(bodies.length, fns);
  bodies.forEach((_, i) => uleb(i, fns));
  const exps: number[] = [];
  uleb(names.length, exps);
  names.forEach((n, i) => {
    name(n, exps);
    exps.push(0x00);
    uleb(i, exps);
  });
  const code: number[] = [];
  uleb(bodies.length, code);
  for (const b of bodies) code.push(...b.encode());
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, types),
    ...section(2, imports),
    ...section(3, fns),
    ...section(7, exps),
    ...section(10, code),
  ]);
}
