/**
 * kernels.ts — the WebAssembly SIMD kernels, written with emit.ts.
 *
 * Each kernel does exactly the arithmetic of its JavaScript counterpart, in
 * the same order and without fused multiply-add, so the two paths give
 * bit-identical results (test/acceleration.test.ts checks this).
 *
 *   fft(re, im, src, interleaved,    complex FFT into split re/im arrays from an
 *       tw, rev, n, log2, sign)       interleaved or split source, same radix-4
 *                                     schedule as FFT in fft.ts
 *
 * Pointers are byte offsets into the imported memory. The signal kernels
 * (correlation, sinc interpolation, harmonic oscillator bank, DFT bins,
 * weighted row sums) are a second module with its own memory; signal.ts holds their JavaScript counterparts.
 */

import { Body, encodeModule, F64, I32, V128 } from './emit.ts';

/** `for (i = init; i < end; i += step) body` with unsigned compare. */
function loopRange(b: Body, i: number, init: () => void, end: () => void, step: () => void, body: () => void): void {
  init();
  b.set(i);
  b.block(() =>
    b.loop(() => {
      b.get(i);
      end();
      b.geU().brIf(1);
      body();
      b.get(i);
      step();
      b.add().set(i);
      b.br(0);
    }),
  );
}

/**
 * Complex FFT on split real/imaginary arrays (same schedule and arithmetic as
 * FFT.transformJs in fft.ts). The bit-reversal permutation is done out of
 * place while copying the input in, from either an interleaved (re, im, …)
 * or a split source, so callers never need a separate (de)interleave pass.
 *
 * Radix-4 stages with quarter length q ≥ 2 run two butterflies per step with
 * f64x2 lanes (k, k + 1): every multiply and add then works on plain lanes,
 * with no shuffles. Their twiddles are stored per pair of k as
 * (w1r, w1r′, w1i, w1i′, w2r, w2r′, w2i, w2i′); the q = 1 stage (even log2)
 * and the radix-2 stage (odd log2) are scalar.
 */
function fftSplitKernel(): Body {
  // params: re, im, src, interleaved, tw, rev, n, log2, sign
  const b = new Body([I32, I32, I32, I32, I32, I32, I32, I32, F64]);
  const [RE, IM, SRC, INTER, TW, REV, N, LOG2, SG] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  const i = b.local(I32);
  const j = b.local(I32);
  const len = b.local(I32);
  const len8 = b.local(I32);
  const L = b.local(I32);
  const s = b.local(I32);
  const k = b.local(I32);
  const t = b.local(I32);
  const o = b.local(I32);
  const r0 = b.local(I32);
  const m0 = b.local(I32);
  const nsg = b.local(F64);

  // Permuted copy: re[i] = src[rev[i]].
  loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(1), () => {
    b.get(REV).get(i).i32(2).shl().add().i32Load().set(j);
    b.get(RE).get(i).i32(3).shl().add().set(r0);
    b.get(IM).get(i).i32(3).shl().add().set(m0);
    b.get(INTER).if(() => {
      b.get(SRC).get(j).i32(4).shl().add().set(o);
      b.get(r0).get(o).f64Load().f64Store();
      b.get(m0).get(o).f64Load(8).f64Store();
    });
    b.get(INTER).eqz().if(() => {
      b.get(SRC).get(j).i32(3).shl().add().set(o);
      b.get(r0).get(o).f64Load().f64Store();
      b.get(m0).get(o).get(N).i32(3).shl().add().f64Load().f64Store();
    });
  });

  // Odd log2: radix-2 stage of length 2 (x[a] + x[a+1], x[a] − x[a+1]).
  const xr = b.local(F64);
  b.i32(1).set(len);
  b.get(LOG2).i32(1).and().if(() => {
    loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(2), () => {
      for (const base of [RE, IM]) {
        b.get(base).get(i).i32(3).shl().add().set(o);
        b.get(o).f64Load(8).set(xr);
        b.get(o).get(o).f64Load().get(xr).f64Sub().f64Store(8);
        b.get(o).get(o).f64Load().get(xr).f64Add().f64Store();
      }
    });
    b.i32(2).set(len);
  });

  b.get(SG).f64Neg().set(nsg);

  /** One radix-4 butterfly (scalar) or two (vector), on locals of the matching type. */
  function butterfly(vec: boolean): void {
    const T = vec ? V128 : F64;
    const [w1r, w1i, w2r, w2i, ar, ai, br, bi, cr, ci, dr, di, e0r, e0i, e1r, e1i, f0r, f0i, f1r, f1i, sgv, nsgv] = Array.from(
      { length: 22 },
      () => b.local(T),
    );
    const ld = (off: number) => (vec ? b.v128Load(off) : b.f64Load(off));
    const st = (off: number) => (vec ? b.v128Store(off) : b.f64Store(off));
    const mul = () => (vec ? b.vMul() : b.f64Mul());
    const add = () => (vec ? b.vAdd() : b.f64Add());
    const sub = () => (vec ? b.vSub() : b.f64Sub());
    if (vec) {
      b.get(SG).splat().set(sgv);
      b.get(nsg).splat().set(nsgv);
    } else {
      b.get(SG).set(sgv);
      b.get(nsg).set(nsgv);
    }
    const step = vec ? 2 : 1;
    loopRange(b, s, () => b.i32(0), () => b.get(N), () => b.get(L), () => {
      loopRange(b, k, () => b.i32(0), () => b.get(len), () => b.i32(step), () => {
        // Twiddles: w1i and w2i get the sign (conjugate for the inverse).
        b.get(t).get(k).i32(5).shl().add().set(o);
        if (vec) {
          b.get(o); ld(0); b.set(w1r);
          b.get(o); ld(16); b.get(sgv); b.vMul(); b.set(w1i);
          b.get(o); ld(32); b.set(w2r);
          b.get(o); ld(48); b.get(sgv); b.vMul(); b.set(w2i);
        } else {
          b.get(o).f64Load(0).set(w1r);
          b.get(sgv).get(o).f64Load(8).f64Mul().set(w1i);
          b.get(o).f64Load(16).set(w2r);
          b.get(sgv).get(o).f64Load(24).f64Mul().set(w2i);
        }
        b.get(s).get(k).add().i32(3).shl().set(o); // byte offset of i0
        const at = (base: number, quarter: number) => {
          b.get(base).get(o).add();
          for (let q = 0; q < quarter; q++) b.get(len8).add();
        };
        // a, c
        at(RE, 0); ld(0); b.set(ar);
        at(IM, 0); ld(0); b.set(ai);
        at(RE, 2); ld(0); b.set(cr);
        at(IM, 2); ld(0); b.set(ci);
        // b = x1·w2, d = x3·w2: (xr·wr − xi·wi, xr·wi + xi·wr)
        for (const [q, yr, yi] of [[1, br, bi], [3, dr, di]] as const) {
          at(RE, q); ld(0); b.set(e0r);
          at(IM, q); ld(0); b.set(e0i);
          b.get(e0r).get(w2r); mul(); b.get(e0i).get(w2i); mul(); sub(); b.set(yr);
          b.get(e0r).get(w2i); mul(); b.get(e0i).get(w2r); mul(); add(); b.set(yi);
        }
        b.get(ar).get(br); add(); b.set(e0r);
        b.get(ai).get(bi); add(); b.set(e0i);
        b.get(ar).get(br); sub(); b.set(e1r);
        b.get(ai).get(bi); sub(); b.set(e1i);
        b.get(cr).get(dr); add(); b.set(f0r);
        b.get(ci).get(di); add(); b.set(f0i);
        b.get(cr).get(dr); sub(); b.set(f1r);
        b.get(ci).get(di); sub(); b.set(f1i);
        // g0 = f0·w1 (into br, bi); h1 = f1·w1 (into cr, ci); g1 = (sg·h1i, −sg·h1r) (into dr, di)
        b.get(f0r).get(w1r); mul(); b.get(f0i).get(w1i); mul(); sub(); b.set(br);
        b.get(f0r).get(w1i); mul(); b.get(f0i).get(w1r); mul(); add(); b.set(bi);
        b.get(f1r).get(w1r); mul(); b.get(f1i).get(w1i); mul(); sub(); b.set(cr);
        b.get(f1r).get(w1i); mul(); b.get(f1i).get(w1r); mul(); add(); b.set(ci);
        b.get(sgv).get(ci); mul(); b.set(dr);
        b.get(nsgv).get(cr); mul(); b.set(di);
        at(RE, 0); b.get(e0r).get(br); add(); st(0);
        at(IM, 0); b.get(e0i).get(bi); add(); st(0);
        at(RE, 2); b.get(e0r).get(br); sub(); st(0);
        at(IM, 2); b.get(e0i).get(bi); sub(); st(0);
        at(RE, 1); b.get(e1r).get(dr); add(); st(0);
        at(IM, 1); b.get(e1i).get(di); add(); st(0);
        at(RE, 3); b.get(e1r).get(dr); sub(); st(0);
        at(IM, 3); b.get(e1i).get(di); sub(); st(0);
      });
    });
  }

  b.get(TW).set(t);
  b.block(() =>
    b.loop(() => {
      b.get(len).get(N).geU().brIf(1);
      b.get(len).i32(2).shl().set(L);
      b.get(len).i32(3).shl().set(len8);
      b.get(len).i32(2).ltU().if(() => butterfly(false));
      b.get(len).i32(2).geU().if(() => butterfly(true));
      b.get(t).get(len).i32(5).shl().add().set(t);
      b.get(L).set(len);
      b.br(0);
    }),
  );
  return b;
}

/** The kernel module's bytes (a few KB, built once). */
export function kernelModuleBytes(): Uint8Array<ArrayBuffer> {
  return encodeModule({ fft: fftSplitKernel() });
}

/**
 * Sum of products of two vectors, four lanes: Σ a[i]·b[i], tail in lane 0,
 * result (l0 + l2) + (l1 + l3). f32 inputs are widened to f64 first.
 */
function dotKernel(wide: boolean): Body {
  // params: a, b, n → f64
  const b = new Body([I32, I32, I32], [F64]);
  const [A, B, N] = [0, 1, 2];
  const [i, end] = [b.local(I32), b.local(I32)];
  const [s0, s1] = [b.local(V128), b.local(V128)];
  const tail = b.local(F64);
  const w = wide ? 8 : 4;
  const ld = (off: number) => (wide ? b.v128Load(off) : b.f32x2LoadPromote(off));
  b.get(N).i32(-4).and().set(end);
  loopRange(b, i, () => b.i32(0), () => b.get(end), () => b.i32(4), () => {
    b.get(s0).get(A); ld(0); b.get(B); ld(0); b.vMul().vAdd().set(s0);
    b.get(s1).get(A); ld(2 * w); b.get(B); ld(2 * w); b.vMul().vAdd().set(s1);
    b.get(A).i32(4 * w).add().set(A);
    b.get(B).i32(4 * w).add().set(B);
  });
  b.get(s0).f64Lane(0).set(tail);
  loopRange(b, i, () => b.get(end), () => b.get(N), () => b.i32(1), () => {
    const one = (p: number) => (wide ? b.get(p).f64Load() : b.get(p).f32LoadPromote());
    b.get(tail); one(A); one(B); b.f64Mul().f64Add().set(tail);
    b.get(A).i32(w).add().set(A);
    b.get(B).i32(w).add().set(B);
  });
  b.get(tail).get(s1).f64Lane(0).f64Add();
  b.get(s0).f64Lane(1).get(s1).f64Lane(1).f64Add().f64Add();
  return b;
}

/**
 * Windowed-sinc interpolation of x (f32, length L) at positions tau[0..n)
 * with the kernel tabulated at `res` points per zero crossing. Cutoff `fc`,
 * or, when fc is 0, min(1, 1/(tau[i+1] − tau[i]))·rolloff.
 */
function sincKernel(): Body {
  // params: out (f32), x (f32), L, table (f32), tau (f64), n, halfWidth, fc, rolloff, res
  const b = new Body([I32, I32, I32, I32, I32, I32, F64, F64, F64, F64]);
  const [OUT, X, L, TABLE, TAU, N, HW, FC, ROLL, RES] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const [i, k, hi, end, px, p0, p1] = Array.from({ length: 7 }, () => b.local(I32));
  const [t, fc, reach, tail] = Array.from({ length: 4 }, () => b.local(F64));
  const [s0, s1, tv, sv, v, vi, a0, a1, lo] = Array.from({ length: 9 }, () => b.local(V128));
  /** Weights of taps k + off, k + off + 1, times the samples, added to `acc`. */
  const pair = (off: number, acc: number, single: boolean) => {
    b.get(tv).get(k).i32(off).add().f64ConvertI32S().splat().v128Const(0, 1).vAdd().vSub().vAbs().get(sv).vMul().set(v);
    b.get(v).vTruncU().set(vi);
    b.get(TABLE).get(vi).i32Lane(0).i32(2).shl().add().set(p0);
    b.get(p0).f32x2LoadPromote().set(a0);
    if (single) {
      // One tap: lane 0 only.
      b.get(tail).get(px).f32LoadPromote();
      b.get(a0).f64Lane(0);
      b.get(v).get(vi).vConvertU().vSub().f64Lane(0);
      b.get(a0).f64Lane(1).get(a0).f64Lane(0).f64Sub().f64Mul().f64Add().f64Mul().f64Add().set(tail);
      return;
    }
    b.get(TABLE).get(vi).i32Lane(1).i32(2).shl().add().set(p1);
    b.get(p1).f32x2LoadPromote().set(a1);
    b.get(a0).get(a1).zipLo().set(lo);
    b.get(acc).get(px).f32x2LoadPromote(4 * off);
    b.get(lo).get(v).get(vi).vConvertU().vSub();
    b.get(a0).get(a1).zipHi().get(lo).vSub().vMul().vAdd().vMul().vAdd().set(acc);
  };
  loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(1), () => {
    b.get(TAU).f64Load().set(t);
    b.get(FC).set(fc);
    b.get(FC).f64(0).f64Eq().if(() => {
      b.f64(1).f64(1).get(TAU).f64Load(8).get(t).f64Sub().f64Div().f64Min().get(ROLL).f64Mul().set(fc);
    });
    b.get(HW).get(fc).f64Div().set(reach);
    b.get(t).get(reach).f64Sub().f64Ceil().i32TruncSatF64S().set(k);
    b.get(k).i32(0).ltS().if(() => b.i32(0).set(k));
    b.get(t).get(reach).f64Add().f64Floor().i32TruncSatF64S().i32(1).add().set(hi);
    b.get(hi).get(L).gtS().if(() => b.get(L).set(hi));
    b.f64(0).set(tail);
    b.get(k).get(hi).ltS().if(() => {
      b.get(t).splat().set(tv);
      b.get(fc).get(RES).f64Mul().splat().set(sv);
      b.v128Const(0, 0).set(s0);
      b.v128Const(0, 0).set(s1);
      b.get(X).get(k).i32(2).shl().add().set(px);
      b.get(k).get(hi).get(k).sub().i32(-4).and().add().set(end);
      loopRange(b, k, () => b.get(k), () => b.get(end), () => b.i32(4), () => {
        pair(0, s0, false);
        pair(2, s1, false);
        b.get(px).i32(16).add().set(px);
      });
      b.get(s0).f64Lane(0).set(tail);
      loopRange(b, k, () => b.get(k), () => b.get(hi), () => b.i32(1), () => {
        pair(0, s0, true);
        b.get(px).i32(4).add().set(px);
      });
      b.get(tail).get(s1).f64Lane(0).f64Add();
      b.get(s0).f64Lane(1).get(s1).f64Lane(1).f64Add().f64Add().set(tail);
    });
    b.get(OUT).get(tail).get(fc).f64Mul().f32DemoteF64().f32Store();
    b.get(OUT).i32(4).add().set(OUT);
    b.get(TAU).i32(8).add().set(TAU);
  });
  return b;
}

/**
 * Harmonic oscillator bank over one frame of n samples. `state` holds six
 * f64 rows of `stride` values, one value per harmonic k = 1..K (K a multiple
 * of 4): amplitude, amplitude step, e^{iψ} (re, im) and its rotation per
 * sample (re, im). out[s] = Σ_k (a_k + s·da_k)·cos(k·φ_s + ψ_k(s)), with
 * cos φ_s, sin φ_s given in c1, s1. e^{ikφ} runs in steps of four harmonics.
 */
function bankKernel(): Body {
  // params: out (f64), c1, s1 (f64), n, state, stride, K
  const b = new Body([I32, I32, I32, I32, I32, I32, I32]);
  const [OUT, C1, S1, N, STATE, STRIDE, K] = [0, 1, 2, 3, 4, 5, 6];
  const [s, k, row] = [b.local(I32), b.local(I32), b.local(I32)];
  const ptr = Array.from({ length: 6 }, () => b.local(I32));
  const [c, d, c2, d2, c3, d3] = Array.from({ length: 6 }, () => b.local(F64));
  const [t, z4r, z4i, acc0, acc1, er, ei, rr, ri, tmp] = Array.from({ length: 10 }, () => b.local(V128));
  const ph = [
    [b.local(V128), b.local(V128)],
    [b.local(V128), b.local(V128)],
  ];
  // (x + iy)·(c + id) into (p, q), scalar.
  const cmul = (p: number, q: number, x: number, y: number) => {
    b.get(x).get(c).f64Mul().get(y).get(d).f64Mul().f64Sub();
    b.get(x).get(d).f64Mul().get(y).get(c).f64Mul().f64Add();
    b.set(q).set(p);
  };
  b.get(STRIDE).i32(3).shl().set(row);
  loopRange(b, s, () => b.i32(0), () => b.get(N), () => b.i32(1), () => {
    b.get(C1).f64Load().set(c);
    b.get(S1).f64Load().set(d);
    cmul(c2, d2, c, d);
    cmul(c3, d3, c2, d2);
    b.get(c).splat().get(c2).splat().zipLo().set(ph[0][0]);
    b.get(d).splat().get(d2).splat().zipLo().set(ph[0][1]);
    // z⁴ = z³·z, reusing (c2, d2).
    cmul(c2, d2, c3, d3);
    b.get(c3).splat().get(c2).splat().zipLo().set(ph[1][0]);
    b.get(d3).splat().get(d2).splat().zipLo().set(ph[1][1]);
    b.get(c2).splat().set(z4r);
    b.get(d2).splat().set(z4i);
    b.get(s).f64ConvertI32S().splat().set(t);
    b.v128Const(0, 0).set(acc0);
    b.v128Const(0, 0).set(acc1);
    b.get(STATE).set(ptr[0]);
    for (let r = 1; r < 6; r++) b.get(ptr[r - 1]).get(row).add().set(ptr[r]);
    loopRange(b, k, () => b.i32(0), () => b.get(K), () => b.i32(4), () => {
      for (const h of [0, 1] as const) {
        const [kr, ki] = ph[h];
        const off = 16 * h;
        const acc = h ? acc1 : acc0;
        b.get(ptr[2]).v128Load(off).set(er);
        b.get(ptr[3]).v128Load(off).set(ei);
        b.get(ptr[4]).v128Load(off).set(rr);
        b.get(ptr[5]).v128Load(off).set(ri);
        b.get(acc);
        b.get(ptr[0]).v128Load(off).get(ptr[1]).v128Load(off).get(t).vMul().vAdd();
        b.get(kr).get(er).vMul().get(ki).get(ei).vMul().vSub().vMul().vAdd().set(acc);
        b.get(ptr[2]).get(er).get(rr).vMul().get(ei).get(ri).vMul().vSub().v128Store(off);
        b.get(ptr[3]).get(er).get(ri).vMul().get(ei).get(rr).vMul().vAdd().v128Store(off);
        b.get(kr).get(z4r).vMul().get(ki).get(z4i).vMul().vSub().set(tmp);
        b.get(kr).get(z4i).vMul().get(ki).get(z4r).vMul().vAdd().set(ki);
        b.get(tmp).set(kr);
      }
      for (let r = 0; r < 6; r++) b.get(ptr[r]).i32(32).add().set(ptr[r]);
    });
    b.get(OUT);
    b.get(acc0).get(acc1).vAdd().set(tmp);
    b.get(tmp).f64Lane(0).get(tmp).f64Lane(1).f64Add().f64Store();
    for (const p of [OUT, C1, S1]) b.get(p).i32(8).add().set(p);
  });
  return b;
}

/**
 * One DFT bin of two real sequences: out = (Σ a·c, Σ a·s, Σ b·c, Σ b·s) with
 * (c, s) = tw[(i·step) & mask], interleaved; even and odd i are summed apart.
 */
function binKernel(): Body {
  // params: out (f64), a, b (f64), tw, n, step, mask
  const b = new Body([I32, I32, I32, I32, I32, I32, I32]);
  const [OUT, A, B, TW, N, STEP, MASK] = [0, 1, 2, 3, 4, 5, 6];
  const [i, j, odd] = [b.local(I32), b.local(I32), b.local(I32)];
  const acc = [
    [b.local(V128), b.local(V128)],
    [b.local(V128), b.local(V128)],
  ];
  const t = b.local(V128);
  const term = (h: 0 | 1) => {
    b.get(TW).get(j).i32(4).shl().add().v128Load().set(t);
    b.get(acc[h][0]).get(t).get(A).f64Load(8 * h).splat().vMul().vAdd().set(acc[h][0]);
    b.get(acc[h][1]).get(t).get(B).f64Load(8 * h).splat().vMul().vAdd().set(acc[h][1]);
    b.get(j).get(STEP).add().get(MASK).and().set(j);
  };
  b.get(N).i32(1).and().set(odd);
  loopRange(b, i, () => b.i32(0), () => b.get(N).get(odd).sub(), () => b.i32(2), () => {
    term(0);
    term(1);
    b.get(A).i32(16).add().set(A);
    b.get(B).i32(16).add().set(B);
  });
  b.get(odd).if(() => term(0));
  b.get(OUT).get(acc[0][0]).get(acc[1][0]).vAdd().v128Store();
  b.get(OUT).get(acc[0][1]).get(acc[1][1]).vAdd().v128Store(16);
  return b;
}

/**
 * Weighted sum of many rows: out[i] = init + Σ_t w_t·row_t[i], terms in order,
 * for i < n rounded up to a multiple of 8. `terms` holds 16 bytes per term:
 * w (f64), the row's byte address (i32), 4 unused.
 */
function rowsKernel(): Body {
  // params: out (f64), n, terms, count, init
  const b = new Body([I32, I32, I32, I32, F64]);
  const [OUT, N, TERMS, COUNT, INIT] = [0, 1, 2, 3, 4];
  const [i, t, end, p] = Array.from({ length: 4 }, () => b.local(I32));
  const [w, init] = [b.local(V128), b.local(V128)];
  const acc = Array.from({ length: 4 }, () => b.local(V128));
  b.get(INIT).splat().set(init);
  b.get(TERMS).get(COUNT).i32(4).shl().add().set(end);
  b.get(N).i32(3).shl().set(N);
  loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(64), () => {
    for (const a of acc) b.get(init).set(a);
    loopRange(b, t, () => b.get(TERMS), () => b.get(end), () => b.i32(16), () => {
      b.get(t).v128Load64Splat().set(w);
      b.get(t).i32Load(8).get(i).add().set(p);
      acc.forEach((a, q) => b.get(a).get(w).get(p).v128Load(16 * q).vMul().vAdd().set(a));
    });
    b.get(OUT).get(i).add().set(p);
    acc.forEach((a, q) => b.get(p).get(a).v128Store(16 * q));
  });
  return b;
}

/** The signal module's bytes. */
export function signalModuleBytes(): Uint8Array<ArrayBuffer> {
  return encodeModule({ dot32: dotKernel(false), dot64: dotKernel(true), sinc: sincKernel(), bank: bankKernel(), bin: binKernel(), rows: rowsKernel() });
}
