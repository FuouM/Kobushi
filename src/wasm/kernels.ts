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
 *   axpy(y, x, a, n)                 y[i] += a·x[i]
 *   matmul(out, a, b, M, K, N)       out[M×N] += a[M×K]·b[K×N], skipping a = 0
 *
 * Pointers are byte offsets into the imported memory.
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

function axpyKernel(): Body {
  // params: y, x, a, n
  const b = new Body([I32, I32, F64, I32]);
  const [Y, X, A, N] = [0, 1, 2, 3];
  const i = b.local(I32);
  const py = b.local(I32);
  const px = b.local(I32);
  const av = b.local(V128);
  b.get(A).splat().set(av);
  b.i32(0).set(i);
  // Pairs, then the odd last element.
  b.block(() =>
    b.loop(() => {
      b.get(i).i32(1).add().get(N).geU().brIf(1);
      b.get(Y).get(i).i32(3).shl().add().set(py);
      b.get(X).get(i).i32(3).shl().add().set(px);
      b.get(py).get(py).v128Load().get(av).get(px).v128Load().vMul().vAdd().v128Store();
      b.get(i).i32(2).add().set(i);
      b.br(0);
    }),
  );
  b.get(i).get(N).ltU().if(() => {
    b.get(Y).get(i).i32(3).shl().add().set(py);
    b.get(X).get(i).i32(3).shl().add().set(px);
    b.get(py).get(py).f64Load().get(A).get(px).f64Load().f64Mul().f64Add().f64Store();
  });
  return b;
}

const AXPY = 1; // function index of axpy in the module below

function matmulKernel(): Body {
  // params: out, a, b, M, K, N
  const b = new Body([I32, I32, I32, I32, I32, I32]);
  const [OUT, A, B, M, K, N] = [0, 1, 2, 3, 4, 5];
  const i = b.local(I32);
  const k = b.local(I32);
  const row = b.local(I32);
  const pa = b.local(I32);
  const v = b.local(F64);
  loopRange(b, i, () => b.i32(0), () => b.get(M), () => b.i32(1), () => {
    b.get(OUT).get(i).get(N).mul().i32(3).shl().add().set(row);
    b.get(A).get(i).get(K).mul().i32(3).shl().add().set(pa);
    loopRange(b, k, () => b.i32(0), () => b.get(K), () => b.i32(1), () => {
      b.get(pa).get(k).i32(3).shl().add().f64Load().set(v);
      b.get(v).f64(0).f64Eq().eqz().if(() => {
        b.get(row).get(B).get(k).get(N).mul().i32(3).shl().add().get(v).get(N).call(AXPY);
      });
    });
  });
  return b;
}

/** The kernel module's bytes (a few KB, built once). */
export function kernelModuleBytes(): Uint8Array<ArrayBuffer> {
  return encodeModule({ fft: fftSplitKernel(), axpy: axpyKernel(), matmul: matmulKernel() });
}
