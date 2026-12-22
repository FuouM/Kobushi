/**
 * pghi.ts — Phase Gradient Heap Integration for one frame (Algorithm 1 of
 *   Z. Průša and N. Holighaus, "Phase vocoder done right," Proc. EUSIPCO
 *   2017, pp. 976–980, arXiv:2202.07382;
 * the real-time variant (RTPGHI) of
 *   Z. Průša, P. Balazs and P. L. Søndergaard, "A noniterative method for
 *   reconstruction of phase from STFT magnitude," IEEE/ACM Trans. ASLP
 *   25(5):1154–1164, 2017).
 * Implemented from the paper. Phases are measured from the window centre.
 *
 * Input per frame: synthesis magnitudes of the previous and current frame,
 * the phase time derivative Δt (rad/sample) of the current frame and the
 * phase frequency difference Δf (rad per bin, already scaled to the
 * synthesis lattice). Bins of the current frame above tol·max(both frames)
 * are integrated outward from the largest coefficients with a max-heap that
 * starts with the previous frame's bins: popping a previous-frame bin
 * assigns the same bin in the current frame (trapezoidal rule on Δt over the
 * synthesis hop), popping a current-frame bin assigns its two neighbours
 * (trapezoidal rule on Δf). Bins below the tolerance get random phase.
 */

export class PghiIntegrator {
  private readonly half: number;
  private readonly tol: number;
  private readonly prevPhase: Float64Array;
  private readonly prevDt: Float64Array;
  private readonly todo: Uint8Array;
  private readonly heapKey: Float64Array;
  private readonly heapId: Int32Array;
  private heapSize = 0;
  private seed = 0x9e3779b9;

  /** `N`: FFT size; `tol`: relative magnitude tolerance (paper: 1e-6). */
  constructor(N: number, tol: number) {
    this.half = N >> 1;
    this.tol = tol;
    const n = this.half + 1;
    this.prevPhase = new Float64Array(n);
    this.prevDt = new Float64Array(n);
    this.todo = new Uint8Array(n);
    this.heapKey = new Float64Array(2 * n);
    this.heapId = new Int32Array(2 * n);
  }

  private random(): number {
    let t = (this.seed = (this.seed + 0x6d2b79f5) | 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Put (key, id) at heap slot i, moving larger entries below it up. */
  private siftDown(i: number, key: number, id: number): void {
    const { heapKey, heapId, heapSize: n } = this;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= n) break;
      if (c + 1 < n && heapKey[c + 1] > heapKey[c]) c++;
      if (heapKey[c] <= key) break;
      heapKey[i] = heapKey[c];
      heapId[i] = heapId[c];
      i = c;
    }
    heapKey[i] = key;
    heapId[i] = id;
  }

  private push(key: number, id: number): void {
    const { heapKey, heapId } = this;
    let i = this.heapSize++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapKey[p] >= key) break;
      heapKey[i] = heapKey[p];
      heapId[i] = heapId[p];
      i = p;
    }
    heapKey[i] = key;
    heapId[i] = id;
  }

  /** Remove the largest entry. */
  private drop(): void {
    const n = --this.heapSize;
    if (n > 0) this.siftDown(0, this.heapKey[n], this.heapId[n]);
  }

  /** Start a new integration: the frame keeps `phase` (e.g. the analysis phase). */
  start(phase: Float64Array, dt: Float64Array, out: Float64Array): void {
    out.set(phase);
    this.prevPhase.set(phase);
    this.prevDt.set(dt);
  }

  /** Algorithm 1 for the current frame; `hop` is the synthesis hop. */
  frame(sPrev: Float64Array, sCur: Float64Array, dt: Float64Array, df: Float64Array, hop: number, out: Float64Array): void {
    const { half, todo, prevPhase, prevDt } = this;
    let max = 0;
    for (let m = 0; m <= half; m++) max = Math.max(max, sPrev[m], sCur[m]);
    const abstol = this.tol * max;
    let remaining = 0;
    this.heapSize = 0;
    for (let m = 0; m <= half; m++) {
      if (sCur[m] > abstol) {
        todo[m] = 1;
        remaining++;
        this.heapKey[this.heapSize] = sPrev[m];
        this.heapId[this.heapSize++] = m;
      } else {
        todo[m] = 0;
        out[m] = 2 * Math.PI * this.random();
      }
    }
    for (let i = (this.heapSize >> 1) - 1; i >= 0; i--) this.siftDown(i, this.heapKey[i], this.heapId[i]);
    const cur = half + 1;
    while (remaining > 0) {
      const id = this.heapId[0];
      if (id < cur) {
        const m = id;
        if (todo[m]) {
          out[m] = prevPhase[m] + (hop / 2) * (prevDt[m] + dt[m]);
          todo[m] = 0;
          remaining--;
          // The current frame's bin takes the popped entry's place.
          this.siftDown(0, sCur[m], m + cur);
        } else this.drop();
        continue;
      }
      const m = id - cur;
      let replaced = false;
      for (const q of [m + 1, m - 1]) {
        if (q < 0 || q > half || !todo[q]) continue;
        out[q] = out[m] + ((q - m) * (df[m] + df[q])) / 2;
        todo[q] = 0;
        remaining--;
        if (replaced) this.push(sCur[q], q + cur);
        else this.siftDown(0, sCur[q], q + cur);
        replaced = true;
      }
      if (!replaced) this.drop();
    }
    prevPhase.set(out);
    prevDt.set(dt);
  }
}
