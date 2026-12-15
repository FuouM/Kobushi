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

  private push(key: number, id: number): void {
    let i = this.heapSize++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.heapKey[p] >= key) break;
      this.heapKey[i] = this.heapKey[p];
      this.heapId[i] = this.heapId[p];
      i = p;
    }
    this.heapKey[i] = key;
    this.heapId[i] = id;
  }

  private pop(): number {
    const top = this.heapId[0];
    const n = --this.heapSize;
    const key = this.heapKey[n];
    const id = this.heapId[n];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= n) break;
      if (c + 1 < n && this.heapKey[c + 1] > this.heapKey[c]) c++;
      if (this.heapKey[c] <= key) break;
      this.heapKey[i] = this.heapKey[c];
      this.heapId[i] = this.heapId[c];
      i = c;
    }
    this.heapKey[i] = key;
    this.heapId[i] = id;
    return top;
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
        this.push(sPrev[m], m);
      } else {
        todo[m] = 0;
        out[m] = 2 * Math.PI * this.random();
      }
    }
    const cur = half + 1;
    while (remaining > 0) {
      const id = this.pop();
      if (id < cur) {
        const m = id;
        if (todo[m]) {
          out[m] = prevPhase[m] + (hop / 2) * (prevDt[m] + dt[m]);
          todo[m] = 0;
          remaining--;
          this.push(sCur[m], m + cur);
        }
      } else {
        const m = id - cur;
        if (m + 1 <= half && todo[m + 1]) {
          out[m + 1] = out[m] + (df[m] + df[m + 1]) / 2;
          todo[m + 1] = 0;
          remaining--;
          this.push(sCur[m + 1], m + 1 + cur);
        }
        if (m - 1 >= 0 && todo[m - 1]) {
          out[m - 1] = out[m] - (df[m] + df[m - 1]) / 2;
          todo[m - 1] = 0;
          remaining--;
          this.push(sCur[m - 1], m - 1 + cur);
        }
      }
    }
    prevPhase.set(out);
    prevDt.set(dt);
  }
}
