/**
 * kernels.ts — the WebAssembly SIMD kernels, written with emit.ts.
 *
 * Each kernel does exactly the arithmetic of its JavaScript counterpart, in
 * the same order and without fused multiply-add, so the two paths give
 * bit-identical results (test/acceleration.test.ts checks this).
 *
 *   fft(z, tw, rev, n, log2, sign)   in-place complex FFT, interleaved re/im,
 *                                     same radix-4 schedule as FFT in fft.ts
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

function fftKernel(): Body {
  // params: z, tw, rev, n, log2, sign
  const b = new Body([I32, I32, I32, I32, I32, F64]);
  const [Z, TW, REV, N, LOG2, SG] = [0, 1, 2, 3, 4, 5];
  const i = b.local(I32);
  const j = b.local(I32);
  const p0 = b.local(I32);
  const p1 = b.local(I32);
  const p2 = b.local(I32);
  const p3 = b.local(I32);
  const len = b.local(I32);
  const len16 = b.local(I32);
  const L = b.local(I32);
  const s = b.local(I32);
  const k = b.local(I32);
  const t = b.local(I32);
  const o = b.local(I32);
  const [va, vb, vc, vd, e0, e1, f0, f1, g0, g1, w1, w2, sgv, rot] = Array.from({ length: 14 }, () => b.local(V128));

  // Bit-reversal permutation.
  loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(1), () => {
    b.get(REV).get(i).i32(2).shl().add().i32Load().set(j);
    b.get(j).get(i).gtU().if(() => {
      b.get(Z).get(i).i32(4).shl().add().set(p0);
      b.get(Z).get(j).i32(4).shl().add().set(p1);
      b.get(p0).v128Load().set(va);
      b.get(p0).get(p1).v128Load().v128Store();
      b.get(p1).get(va).v128Store();
    });
  });

  // Odd log2: one radix-2 stage of length 2 first.
  b.i32(1).set(len);
  b.get(LOG2).i32(1).and().if(() => {
    loopRange(b, i, () => b.i32(0), () => b.get(N), () => b.i32(2), () => {
      b.get(Z).get(i).i32(4).shl().add().set(p0);
      b.get(p0).v128Load().set(va);
      b.get(p0).v128Load(16).set(vb);
      b.get(p0).get(va).get(vb).vAdd().v128Store();
      b.get(p0).get(va).get(vb).vSub().v128Store(16);
    });
    b.i32(2).set(len);
  });

  // sgv = (1, sign) conjugates twiddles for the inverse; rot = (sign, −sign) applies ∓i.
  b.v128Const(1, 0).get(SG).splat().v128Const(0, 1).vMul().vAdd().set(sgv);
  b.get(SG).splat().v128Const(1, -1).vMul().set(rot);

  const cmul = (x: number, w: number) => {
    b.get(x).get(w).dupLane(0).vMul();
    b.get(x).get(x).swapLanes().get(w).dupLane(1).vMul().v128Const(-1, 1).vMul();
    b.vAdd();
  };

  b.get(TW).set(t);
  b.block(() =>
    b.loop(() => {
      b.get(len).get(N).geU().brIf(1);
      b.get(len).i32(2).shl().set(L);
      b.get(len).i32(4).shl().set(len16);
      loopRange(b, s, () => b.i32(0), () => b.get(N), () => b.get(L), () => {
        loopRange(b, k, () => b.i32(0), () => b.get(len), () => b.i32(1), () => {
          b.get(t).get(k).i32(32).mul().add().set(o);
          b.get(o).v128Load().get(sgv).vMul().set(w1);
          b.get(o).v128Load(16).get(sgv).vMul().set(w2);
          b.get(Z).get(s).get(k).add().i32(4).shl().add().set(p0);
          b.get(p0).get(len16).add().set(p1);
          b.get(p1).get(len16).add().set(p2);
          b.get(p2).get(len16).add().set(p3);
          b.get(p0).v128Load().set(va);
          b.get(p1).v128Load().set(vb);
          cmul(vb, w2);
          b.set(vb);
          b.get(p2).v128Load().set(vc);
          b.get(p3).v128Load().set(vd);
          cmul(vd, w2);
          b.set(vd);
          b.get(va).get(vb).vAdd().set(e0);
          b.get(va).get(vb).vSub().set(e1);
          b.get(vc).get(vd).vAdd().set(f0);
          b.get(vc).get(vd).vSub().set(f1);
          cmul(f0, w1);
          b.set(g0);
          cmul(f1, w1);
          b.set(g1);
          b.get(g1).get(g1).swapLanes().get(rot).vMul().set(g1);
          b.get(p0).get(e0).get(g0).vAdd().v128Store();
          b.get(p2).get(e0).get(g0).vSub().v128Store();
          b.get(p1).get(e1).get(g1).vAdd().v128Store();
          b.get(p3).get(e1).get(g1).vSub().v128Store();
        });
      });
      b.get(t).get(len).i32(32).mul().add().set(t);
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
  return encodeModule({ fft: fftKernel(), axpy: axpyKernel(), matmul: matmulKernel() });
}
