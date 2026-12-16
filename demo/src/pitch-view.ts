/**
 * Pitch view: a piano-roll canvas with the melody's notes, the f0 curves
 * (source, reference, output) and the source / output waveforms.
 *
 * Interaction (mouse, pen or touch):
 *   - drag a note up or down to change its pitch (semitone steps);
 *   - double-click (or double-tap) a note to split it there, or at its left /
 *     right end to merge it with the previous / next note;
 *   - in fixed-shift mode, drag anywhere in the pitch lane to change the shift;
 *   - elsewhere (ruler, waveforms, empty pitch lane in melody mode), click or
 *     drag to seek; the playhead follows the pointer (scrubbing).
 * Colours come from SoulWindow's timeline tokens (readTokens("--tl-")).
 */

import { mergeNotes, splitNote, MIN_NOTE_S, type Note, type Notes } from './notes.ts';
import type { PitchFrames } from './protocol.ts';

export interface Waveform {
  samples: Float32Array;
  sampleRate: number;
}

export interface PitchViewData {
  /** Seconds shown (the source's duration). */
  duration: number;
  source: Waveform | null;
  sourcePitch: PitchFrames | null;
  /** The sung take's f0, for comparison. */
  reference: PitchFrames | null;
  output: Waveform | null;
  outputPitch: PitchFrames | null;
  /** Output no longer matches the target (an edit since the last render). */
  outputStale: boolean;
  /** Editable notes (melody mode). */
  melody: Notes | null;
  /** Constant shift in semitones (fixed-shift mode), shown as a target line. */
  shift: number | null;
  sampleRate: number;
}

type Layer = 'notes' | 'source' | 'reference' | 'output' | 'waves';

const LAYERS: { id: Layer; label: string; token: string }[] = [
  { id: 'notes', label: 'Notes / target', token: '--tl-clip' },
  { id: 'source', label: 'Source f0', token: '--tl-wave-mix' },
  { id: 'reference', label: 'Sung take f0', token: '--tl-snap' },
  { id: 'output', label: 'Output f0', token: '--tl-pitch' },
  { id: 'waves', label: 'Waveforms', token: '--tl-wave-vocal' },
];

const NOTE_NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const BLACK_KEYS = new Set([1, 3, 6, 8, 10]);
const RULER = 20;
const GUTTER = 40;
const WAVE_H_MIN = 24;
const WAVE_H_MAX = 44;
const GAP = 6;

const hzToMidi = (f: number) => 69 + 12 * Math.log2(f / 440);

/** Relative luminance (0–1) of a `#rgb` / `#rrggbb` / `rgb()` colour; 1 if unparsable. */
function luminance(color: string): number {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color.trim());
  let rgb: number[];
  if (hex) {
    const s = hex[1].length === 3 ? [...hex[1]].map((c) => c + c).join('') : hex[1];
    rgb = [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
  } else {
    const m = /rgba?\(([^)]+)\)/.exec(color);
    if (!m) return 1;
    rgb = m[1].split(',').slice(0, 3).map(Number);
  }
  const [r, g, b] = rgb.map((v) => v / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export interface PitchView {
  root: HTMLElement;
  update(patch: Partial<PitchViewData>): void;
  setColors(colors: Record<string, string>): void;
  setPlayhead(seconds: number | null): void;
}

export function createPitchView(opts: {
  onNotesChange: (notes: Note[]) => void;
  onShiftChange: (semitones: number) => void;
  onSeek: (seconds: number) => void;
  /** Shown at the right of the hint line under the canvas (e.g. render status). */
  status?: HTMLElement;
}): PitchView {
  const data: PitchViewData = {
    duration: 1,
    source: null,
    sourcePitch: null,
    reference: null,
    output: null,
    outputPitch: null,
    outputStale: false,
    melody: null,
    shift: null,
    sampleRate: 44100,
  };
  const shown: Record<Layer, boolean> = { notes: true, source: true, reference: true, output: true, waves: true };
  let colors: Record<string, string> = {};
  let playhead: number | null = null;
  let range = { lo: 48, hi: 72 };
  let drag:
    | { kind: 'note'; index: number; y0: number; midi0: number; moved: boolean }
    | { kind: 'shift'; y0: number; shift0: number; moved: boolean }
    | { kind: 'seek'; x0: number; y0: number }
    | null = null;

  // ── DOM ──
  const root = document.createElement('div');
  root.className = 'kb-pv';
  const legend = document.createElement('div');
  legend.className = 'kb-pv-legend';
  for (const l of LAYERS) {
    const label = document.createElement('label');
    label.className = 'sw-check';
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.className = 'sw-check-input';
    box.checked = true;
    box.addEventListener('change', () => {
      shown[l.id] = box.checked;
      if (l.id === 'waves') resize();
      else draw();
    });
    const sw = document.createElement('span');
    sw.className = 'kb-pv-swatch';
    sw.style.background = `var(${l.token})`;
    const text = document.createElement('span');
    text.className = 'sw-check-text';
    text.textContent = l.label;
    label.append(box, sw, text);
    legend.append(label);
  }
  const hint = document.createElement('div');
  hint.className = 'ds-muted kb-pv-hint';
  const wrap = document.createElement('div');
  wrap.className = 'kb-pv-canvas';
  const canvas = document.createElement('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', 'Pitch view: notes, f0 curves and waveforms');
  wrap.append(canvas);
  const foot = document.createElement('div');
  foot.className = 'kb-pv-foot';
  foot.append(hint);
  if (opts.status) foot.append(opts.status);
  root.append(legend, wrap, foot);
  const ctx = canvas.getContext('2d')!;
  const font = `11px ${getComputedStyle(document.body).fontFamily}`;

  // ── Geometry ── (the canvas fills .kb-pv-canvas, whose size the page CSS sets)
  let W = 0;
  let H = 0;
  let pitchH = 0;
  let waveH = WAVE_H_MAX;
  const xOf = (t: number) => GUTTER + (t / data.duration) * (W - GUTTER - 4);
  const tOf = (x: number) => Math.max(0, Math.min(data.duration, ((x - GUTTER) / (W - GUTTER - 4)) * data.duration));
  const rowH = () => pitchH / (range.hi - range.lo);
  const yOf = (midi: number) => RULER + (range.hi - midi) * rowH();
  const noteSpan = (n: Note) => {
    const off = data.melody?.offset ?? 0;
    return { x0: xOf(n.start + off), x1: xOf(n.end + off) };
  };

  /**
   * Pitch range from the notes, the source and the shifted target; f0 tracks
   * contribute their 5th–95th percentile so octave-jump frames do not stretch
   * the view (curves are clipped to the lane).
   */
  function computeRange(): void {
    let lo = Infinity;
    let hi = -Infinity;
    const add = (m: number) => {
      lo = Math.min(lo, m);
      hi = Math.max(hi, m);
    };
    const addTrack = (p: PitchFrames | null, shift: number) => {
      if (!p) return;
      const ms: number[] = [];
      for (const f of p.f0) if (f > 0) ms.push(hzToMidi(f) + shift);
      if (ms.length === 0) return;
      ms.sort((a, b) => a - b);
      add(ms[Math.floor(ms.length * 0.05)]);
      add(ms[Math.floor(ms.length * 0.95)]);
    };
    for (const n of data.melody?.notes ?? []) add(n.midi);
    addTrack(data.sourcePitch, 0);
    if (data.shift !== null) addTrack(data.sourcePitch, data.shift);
    if (!data.melody) addTrack(data.outputPitch, 0);
    if (!Number.isFinite(lo)) [lo, hi] = [57, 69];
    lo = Math.floor(lo) - 1;
    hi = Math.ceil(hi) + 2;
    if (hi - lo < 12) {
      const mid = (hi + lo) / 2;
      lo = Math.floor(mid - 6);
      hi = lo + 12;
    }
    range = { lo, hi };
  }

  /** Lanes from the box size: each waveform lane gets 12 % of the height (24–44 px), the pitch lane the rest. */
  function resize(): void {
    W = wrap.clientWidth;
    H = wrap.clientHeight;
    waveH = Math.round(Math.min(WAVE_H_MAX, Math.max(WAVE_H_MIN, (H - RULER) * 0.12)));
    pitchH = Math.max(0, H - RULER - (shown.waves ? GAP + 2 * waveH + GAP : 0));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  // ── Drawing ──
  function drawCurve(p: PitchFrames, shift: number, color: string, width: number, alpha: number, dash: number[] = []): void {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let prev = NaN; // previous frame's pitch, NaN = pen up
    for (let i = 0; i < p.f0.length; i++) {
      const f = p.f0[i];
      if (f <= 0) {
        prev = NaN;
        continue;
      }
      const m = hzToMidi(f) + shift;
      const x = xOf((i * p.hop) / data.sampleRate);
      // A jump of more than half an octave between frames is a tracking
      // jump (octave error, voicing edge), not a glide: lift the pen.
      if (Math.abs(m - prev) <= 6) ctx.lineTo(x, yOf(m));
      else ctx.moveTo(x, yOf(m));
      prev = m;
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawWave(w: Waveform, top: number, color: string, label: string): void {
    ctx.fillStyle = colors.laneAlt;
    ctx.fillRect(GUTTER, top, W - GUTTER, waveH);
    ctx.fillStyle = colors.rulerText;
    ctx.fillText(label, 4, top + waveH / 2 + 4);
    const mid = top + waveH / 2;
    const n = w.samples.length;
    const x1 = Math.min(W - 4, xOf(n / w.sampleRate));
    const spp = n / Math.max(1, x1 - GUTTER);
    ctx.fillStyle = color;
    for (let x = GUTTER; x < x1; x++) {
      const a = Math.floor((x - GUTTER) * spp);
      const b = Math.min(n, Math.floor((x - GUTTER + 1) * spp) + 1);
      let mn = 0;
      let mx = 0;
      for (let i = a; i < b; i++) {
        const v = w.samples[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const h = (waveH / 2 - 2) * Math.min(1, mx);
      const l = (waveH / 2 - 2) * Math.min(1, -mn);
      ctx.fillRect(x, mid - h, 1, Math.max(1, h + l));
    }
  }

  function draw(): void {
    if (W === 0 || H === 0 || !colors.bg) return;
    ctx.font = font;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = colors.bg;
    ctx.fillRect(0, 0, W, H);

    // Piano-roll rows: row m spans yOf(m + ½) … yOf(m − ½), the same band as
    // a note at m. Black-key rows are shaded; the gutter is a keyboard; a
    // line marks each B/C boundary (octave).
    const rh = rowH();
    // Keys stay light/dark like a real keyboard in every theme: on a dark
    // background the lighter text token plays the white keys.
    const darkBg = luminance(colors.bg) < 0.5;
    const whiteKey = darkBg ? colors.rulerText : colors.bg;
    const blackKey = darkBg ? colors.bg : colors.rulerText;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, RULER, W, pitchH);
    ctx.clip();
    ctx.fillStyle = whiteKey;
    ctx.fillRect(0, RULER, GUTTER, pitchH);
    for (let m = range.lo - 1; m <= range.hi; m++) {
      const top = yOf(m + 0.5);
      const black = BLACK_KEYS.has(((m % 12) + 12) % 12);
      if (black) {
        ctx.fillStyle = colors.beat;
        ctx.fillRect(GUTTER, top, W - GUTTER, rh);
      }
      if (black) {
        ctx.fillStyle = blackKey;
        ctx.fillRect(0, top, GUTTER * 0.6, rh);
      } else if (m % 12 === 4 || m % 12 === 11) {
        // E/F and B/C: white keys meet without a black key between them.
        ctx.fillStyle = blackKey;
        ctx.globalAlpha = 0.35;
        ctx.fillRect(0, top - 0.5, GUTTER, 1);
        ctx.globalAlpha = 1;
      }
      if (m % 12 === 0) {
        const bottom = yOf(m - 0.5);
        ctx.fillStyle = colors.laneBorder;
        ctx.fillRect(GUTTER, bottom - 0.5, W - GUTTER, 1);
        if (rh >= 8) {
          ctx.fillStyle = blackKey;
          ctx.fillText(`C${m / 12 - 1}`, GUTTER * 0.6 + 2, bottom - Math.max(1, (rh - 9) / 2));
        }
      }
    }
    ctx.fillStyle = colors.laneBorder;
    ctx.fillRect(GUTTER - 1, RULER, 1, pitchH);
    ctx.restore();

    // Ruler with beats (a melody with a tempo) or seconds.
    ctx.fillStyle = colors.ruler;
    ctx.fillRect(0, 0, W, RULER);
    const melody = data.melody;
    if (melody && melody.bpm > 0) {
      const beat = 60 / melody.bpm;
      for (let k = 0, t = melody.offset; t < data.duration; k++, t = melody.offset + k * beat) {
        if (t < 0) continue;
        const x = xOf(t);
        ctx.fillStyle = k % 4 === 0 ? colors.downbeat : colors.beat;
        ctx.fillRect(x, RULER, 1, pitchH);
        if (k % 4 === 0) {
          ctx.fillStyle = colors.rulerText;
          ctx.fillText(String(k / 4 + 1), x + 3, 14);
        }
      }
    } else {
      const step = data.duration > 20 ? 5 : 1;
      for (let t = 0; t <= data.duration; t += step) {
        const x = xOf(t);
        ctx.fillStyle = colors.beat;
        ctx.fillRect(x, RULER, 1, pitchH);
        ctx.fillStyle = colors.rulerText;
        ctx.fillText(`${t}s`, x + 3, 14);
      }
    }

    // Target, curves: clipped to the pitch lane.
    const thin = W < 600;
    ctx.save();
    ctx.beginPath();
    ctx.rect(GUTTER, RULER, W - GUTTER, pitchH);
    ctx.clip();
    if (shown.notes && melody) {
      for (const [i, n] of melody.notes.entries()) {
        const { x0, x1 } = noteSpan(n);
        const y = yOf(n.midi + 0.5);
        const active = drag?.kind === 'note' && drag.index === i;
        ctx.fillStyle = active ? colors.clipSelected : colors.clip;
        ctx.fillRect(x0 + 1, y + 1, Math.max(2, x1 - x0 - 2), rh - 2);
        ctx.strokeStyle = colors.clipHead;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 1.5, y + 1.5, Math.max(1, x1 - x0 - 3), rh - 3);
      }
    }
    if (shown.notes && data.shift !== null && data.sourcePitch) {
      drawCurve(data.sourcePitch, data.shift, colors.clip, 3, 0.6, [6, 4]);
    }
    if (shown.reference && data.reference) drawCurve(data.reference, 0, colors.snap, thin ? 1 : 1.5, 0.8);
    if (shown.source && data.sourcePitch) drawCurve(data.sourcePitch, 0, colors.waveMix, thin ? 1 : 1.5, 0.8);
    if (shown.output && data.outputPitch) drawCurve(data.outputPitch, 0, colors.pitch, thin ? 1.5 : 2, data.outputStale ? 0.35 : 1);

    // Note names above each note (below it at the top of the lane), on a
    // backing so the curves never cover them; skipped where notes are too
    // narrow for their name.
    if (shown.notes && melody) {
      for (const n of melody.notes) {
        const { x0, x1 } = noteSpan(n);
        const name = `${NOTE_NAMES[((n.midi % 12) + 12) % 12]}${Math.floor(n.midi / 12) - 1}`;
        const tw = ctx.measureText(name).width;
        const lx = Math.max(GUTTER + 1, x0 + 1);
        if (tw + 4 > x1 - lx) continue;
        const top = yOf(n.midi + 0.5);
        const above = top - 13 >= RULER;
        const ty = above ? top - 3 : top + rh + 11;
        ctx.globalAlpha = 0.75;
        ctx.fillStyle = colors.bg;
        ctx.fillRect(lx, ty - 10, tw + 4, 13);
        ctx.globalAlpha = 1;
        ctx.fillStyle = colors.rulerText;
        ctx.fillText(name, lx + 2, ty);
      }
    }
    ctx.restore();

    // Waveforms.
    if (shown.waves) {
      const top = RULER + pitchH + GAP;
      if (data.source) drawWave(data.source, top, colors.waveMix, 'in');
      if (data.output) drawWave(data.output, top + waveH + GAP, colors.waveVocal, 'out');
    }

    if (playhead !== null) {
      ctx.fillStyle = colors.playhead;
      ctx.fillRect(Math.round(xOf(playhead)), 0, 2, H);
    }
  }

  // ── Interaction ──
  function local(ev: PointerEvent): { x: number; y: number } {
    const r = canvas.getBoundingClientRect();
    return { x: ev.clientX - r.left, y: ev.clientY - r.top };
  }
  function noteAt(x: number, y: number): number {
    const notes = data.melody?.notes;
    if (!shown.notes || !notes) return -1;
    const rh = rowH();
    for (let i = 0; i < notes.length; i++) {
      const { x0, x1 } = noteSpan(notes[i]);
      const yc = yOf(notes[i].midi);
      if (x >= x0 && x <= x1 && Math.abs(y - yc) <= Math.max(rh / 2, 8)) return i;
    }
    return -1;
  }
  const inPitchLane = (y: number) => y >= RULER && y < RULER + pitchH;

  // Double click or double tap on a note: two presses on it within DOUBLE_MS and DOUBLE_PX
  // (detected here rather than with dblclick, which touch browsers do not send).
  // Within EDGE_PX (or MIN_NOTE_S, where a split would be refused) of an end it
  // merges with the neighbour on that side; elsewhere it splits.
  const DOUBLE_MS = 350;
  const DOUBLE_PX = 6;
  const EDGE_PX = 8;
  function editAt(i: number, x: number): Note[] | null {
    const melody = data.melody!;
    const { x0, x1 } = noteSpan(melody.notes[i]);
    const edge = Math.max(EDGE_PX, xOf(MIN_NOTE_S) - xOf(0));
    if (x - x0 < edge) return i > 0 ? mergeNotes(melody, i - 1) : null;
    if (x1 - x < edge) return mergeNotes(melody, i);
    return splitNote(melody, i, tOf(x));
  }
  let lastPress: { index: number; x: number; y: number; t: number } | null = null;
  canvas.addEventListener('pointerdown', (ev) => {
    const { x, y } = local(ev);
    canvas.setPointerCapture(ev.pointerId);
    const i = inPitchLane(y) ? noteAt(x, y) : -1;
    const prev = lastPress;
    lastPress = i >= 0 ? { index: i, x, y, t: ev.timeStamp } : null;
    if (i >= 0 && prev?.index === i && ev.timeStamp - prev.t < DOUBLE_MS && Math.hypot(x - prev.x, y - prev.y) < DOUBLE_PX) {
      lastPress = null;
      const notes = editAt(i, x);
      if (notes) {
        data.melody = { ...data.melody!, notes };
        draw();
        opts.onNotesChange(notes.map((n) => ({ ...n })));
      }
      return;
    }
    if (i >= 0) drag = { kind: 'note', index: i, y0: y, midi0: data.melody!.notes[i].midi, moved: false };
    else if (inPitchLane(y) && data.shift !== null && shown.notes) drag = { kind: 'shift', y0: y, shift0: data.shift, moved: false };
    else {
      drag = { kind: 'seek', x0: x, y0: y };
      scrubTo(x);
    }
    draw();
  });
  // Scrub: the playhead follows the pointer at once; seeks are coalesced to one per frame.
  let scrubX: number | null = null;
  function scrubTo(x: number): void {
    const first = scrubX === null;
    scrubX = x;
    playhead = tOf(x);
    draw();
    if (first)
      requestAnimationFrame(() => {
        if (scrubX !== null) opts.onSeek(tOf(scrubX));
        scrubX = null;
      });
  }
  canvas.addEventListener('pointermove', (ev) => {
    const { x, y } = local(ev);
    if (!drag) {
      canvas.style.cursor = inPitchLane(y) && (noteAt(x, y) >= 0 || data.shift !== null) ? 'ns-resize' : 'pointer';
      return;
    }
    if (drag.kind === 'seek') {
      scrubTo(x);
      return;
    }
    const d = Math.round((drag.y0 - y) / rowH());
    if (drag.kind === 'note') {
      const note = data.melody!.notes[drag.index];
      const midi = drag.midi0 + d;
      if (midi !== note.midi) {
        note.midi = midi;
        drag.moved = midi !== drag.midi0;
        range = { lo: Math.min(range.lo, midi - 1), hi: Math.max(range.hi, midi + 2) };
        draw();
      }
    } else {
      const shift = Math.max(-24, Math.min(24, drag.shift0 + d));
      if (shift !== data.shift) {
        data.shift = shift;
        drag.moved = shift !== drag.shift0;
        draw();
      }
    }
  });
  const end = (ev: PointerEvent) => {
    if (!drag) return;
    const { x, y } = local(ev);
    const d = drag;
    drag = null;
    if (d.kind === 'note' && d.moved) opts.onNotesChange(data.melody!.notes.map((n) => ({ ...n })));
    else if (d.kind === 'shift' && d.moved) opts.onShiftChange(data.shift!);
    else if (d.kind === 'seek') {
      scrubX = null;
      opts.onSeek(tOf(x));
    } else if (Math.abs(y - d.y0) < 4) opts.onSeek(tOf(x));
    draw();
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);

  // Refit when the box changes size; the window's resize also catches a new
  // devicePixelRatio (zoom, moving to another screen).
  new ResizeObserver(resize).observe(wrap);
  window.addEventListener('resize', resize);

  return {
    root,
    update(patch) {
      Object.assign(data, patch);
      if (patch.melody) data.melody = { ...patch.melody, notes: patch.melody.notes.map((n) => ({ ...n })) };
      hint.textContent =
        (data.melody
          ? 'Drag a note up or down to change the melody. Double-click (or double-tap) a note to split it, or its end to merge it ' +
            'with the neighbour; Ctrl+Z / Ctrl+Shift+Z undo and redo. '
          : data.shift !== null
            ? 'Drag up or down in the pitch lane to change the shift. '
            : '') + 'Click or drag elsewhere to seek, Space to play or pause.';
      if (!drag) computeRange();
      draw();
    },
    setColors(c) {
      colors = c;
      draw();
    },
    setPlayhead(t) {
      if (t === playhead) return;
      playhead = t;
      draw();
    },
  };
}
