/**
 * Kobushi demo: load a recording (or a synthetic vowel), pick a method and a
 * shift, listen to the result. Processing runs in a Web Worker; nothing leaves
 * the page.
 */

import 'bootstrap-icons/font/bootstrap-icons.css';
import 'soulwindow/css';
import 'soulwindow/css/pro/daw.css';
import './app.css';
import { createSoulWindow } from 'soulwindow/runtime';
import * as v from 'soulwindow/vanilla';
import { synthVoice, decodeWav, encodeWav, toMono, PITCH_SHIFT_METHODS, type PitchShiftMethod } from '../../src/index.ts';
import type { WorkerRequest, WorkerResponse } from './protocol.ts';
import { SW_OPTIONS } from './sw-options.ts';

const sw = createSoulWindow(SW_OPTIONS);

const METHOD_LABELS: Record<PitchShiftMethod, string> = {
  psola: 'TD-PSOLA (keeps formants)',
  wsola: 'WSOLA + resample (formants move)',
  pv: 'Phase vocoder + resample (formants move)',
  'pv-formant': 'Phase vocoder + envelope correction (keeps formants)',
  lpc: 'LPC residual + PSOLA (keeps formants)',
};

// ── Worker ────────────────────────────────────────────────────────────────

type Pending = { resolve: (r: WorkerResponse) => void };
const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const pending = new Map<number, Pending>();
let nextId = 1;
worker.addEventListener('message', (ev: MessageEvent<WorkerResponse>) => {
  pending.get(ev.data.id)?.resolve(ev.data);
  pending.delete(ev.data.id);
});

/** Sends a copy of the samples (the source stays playable and reusable). */
function run<K extends WorkerRequest['kind']>(
  req: Omit<Extract<WorkerRequest, { kind: K }>, 'id'>,
): Promise<Extract<WorkerResponse, { kind: K }>> {
  const id = nextId++;
  const samples = req.samples.slice();
  const { promise, resolve, reject } = Promise.withResolvers<Extract<WorkerResponse, { kind: K }>>();
  pending.set(id, {
    // The worker answers each id with its request's kind, or 'error'.
    resolve: (r) => (r.kind === 'error' ? reject(new Error(r.message)) : resolve(r as Extract<WorkerResponse, { kind: K }>)),
  });
  worker.postMessage({ ...req, id, samples }, [samples.buffer]);
  return promise;
}

// ── DOM helpers ───────────────────────────────────────────────────────────

function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

/** `.ds-settings-row` markup (same as SettingsRow in soulwindow/solid). */
function settingsRow(label: string, control: HTMLElement, desc?: string): HTMLDivElement {
  const left = h('div', { className: 'ds-settings-row-label' }, h('div', { className: 'ds-label' }, label));
  if (desc) left.append(h('div', { className: 'ds-muted ds-settings-row-desc' }, desc));
  return h('div', { className: 'ds-settings-row' }, left, h('div', { className: 'ds-settings-row-control' }, control));
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// ── Header ────────────────────────────────────────────────────────────────

const themeSwitch = v.segmented({
  value: sw.themePref(),
  ariaLabel: 'Theme',
  options: [
    { value: 'system', icon: 'circle-half', title: 'Follow the system' },
    { value: 'light', icon: 'sun', title: 'Light' },
    { value: 'dark', icon: 'moon', title: 'Dark' },
    { value: 'high-contrast', icon: 'eye', title: 'High contrast' },
  ],
  onChange: (id) => sw.setTheme(id),
});
sw.subscribe((s) => themeSwitch.set(s.themePref));

const header = h(
  'header',
  { className: 'kb-header' },
  h(
    'div',
    {},
    h('h1', { className: 'kb-title' }, 'Kobushi'),
    h('p', { className: 'ds-muted kb-sub' }, 'Voice pitch shifting with classic algorithms, in plain TypeScript. Everything runs in this page; nothing is uploaded.'),
  ),
  themeSwitch,
);

// ── Source ────────────────────────────────────────────────────────────────

const fileInput = h('input', { type: 'file', accept: 'audio/*,.wav', hidden: true });
const drop = v.dropZone({ text: 'Drop an audio file here, or click to choose one', icon: 'file-earmark-music' });
drop.tabIndex = 0;
drop.setAttribute('role', 'button');
drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter' || ev.key === ' ') {
    ev.preventDefault();
    fileInput.click();
  }
});
drop.addEventListener('dragover', (ev) => {
  ev.preventDefault();
  drop.setActive(true);
});
drop.addEventListener('dragleave', () => drop.setActive(false));
drop.addEventListener('drop', (ev) => {
  ev.preventDefault();
  drop.setActive(false);
  const f = ev.dataTransfer?.files[0];
  if (f) void loadFile(f);
});
fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (f) void loadFile(f);
  fileInput.value = '';
});

const vibrato = h('input', { type: 'checkbox', className: 'sw-check-input' });
const synthRow = h(
  'div',
  { className: 'sw-row sw-wrap sw-gap-3' },
  v.button({ text: 'Use synthetic voice', icon: 'soundwave', onClick: useSynth }),
  h('label', { className: 'sw-check' }, vibrato, h('span', { className: 'sw-check-text' }, '220 Hz with ±3 % vibrato (else 150 Hz steady)')),
);
const srcInfo = h('div', { className: 'ds-muted' }, 'No source loaded.');
const origAudio = h('audio', { controls: true, className: 'kb-audio' });

const sourceBox = v.groupBox({ title: 'Source', icon: 'mic' });
sourceBox.body.append(drop, fileInput, synthRow, srcInfo, origAudio);

// ── Shift ─────────────────────────────────────────────────────────────────

const methodSel = h('select', { className: 'input-field ds-select' });
for (const m of PITCH_SHIFT_METHODS) methodSel.append(h('option', { value: m }, METHOD_LABELS[m]));

const stSlider = h('input', { type: 'range', min: '-12', max: '12', step: '1', value: '5', className: 'daw-range kb-range' });
const stLabel = h('span', { className: 'kb-st' });
const updateSt = (): void => {
  const st = Number(stSlider.value);
  stLabel.textContent = `${st > 0 ? '+' : ''}${st} st`;
};
stSlider.addEventListener('input', updateSt);
updateSt();

const limitInput = h('input', { type: 'number', min: '0', step: '5', value: '30', className: 'input-field kb-limit' });

const processBtn = v.button({ text: 'Process', icon: 'play-fill', variant: 'primary', disabled: true, onClick: () => void processSource() });
const busy = v.progressBar({ ariaLabel: 'Processing', class: 'kb-busy' });
busy.hidden = true;
const statusSlot = h('div');
const timing = h('div', { className: 'ds-muted kb-timing' });

const shiftBox = v.groupBox({ title: 'Shift', icon: 'sliders' });
shiftBox.body.append(
  settingsRow('Method', methodSel),
  settingsRow('Semitones', h('div', { className: 'sw-row sw-gap-3' }, stSlider, stLabel)),
  settingsRow('Process at most', h('div', { className: 'sw-row sw-gap-3' }, limitInput, h('span', { className: 'ds-muted' }, 's (0 = all)'))),
  h('div', { className: 'sw-row sw-gap-3' }, processBtn, busy),
  statusSlot,
  timing,
);

// ── Result ────────────────────────────────────────────────────────────────

const procAudio = h('audio', { controls: true, className: 'kb-audio' });
const download = h('a', { className: 'win-button', hidden: true }, v.iconText('download', 'Download WAV'));
const resultBox = v.groupBox({ title: 'Result', icon: 'headphones' });
resultBox.body.append(procAudio, h('div', { className: 'sw-row' }, download));

const footer = h(
  'p',
  { className: 'ds-muted kb-footer' },
  'TD-PSOLA (Moulines & Charpentier 1990), WSOLA (Verhelst & Roelands 1993), phase vocoder with identity phase locking ' +
    '(Laroche & Dolson 1999), envelope-corrected phase vocoder, LPC residual shifting (Makhoul 1975); f0 by YIN ' +
    '(de Cheveigné & Kawahara 2002). ',
  h('a', { href: 'https://github.com/FuouM/Kobushi' }, 'Source on GitHub'),
);

document
  .getElementById('app')!
  .append(h('main', { className: 'kb-main' }, header, sourceBox.root, shiftBox.root, resultBox.root, footer));

// ── State ─────────────────────────────────────────────────────────────────

let source: { samples: Float32Array; sampleRate: number; name: string } | null = null;
const urls = new Map<HTMLAudioElement, string>();

function setStatus(text: string, tone: 'info' | 'error' = 'info'): void {
  statusSlot.replaceChildren(text ? v.banner({ text, tone, icon: tone === 'error' ? 'exclamation-triangle' : 'info-circle' }) : '');
}

function play(audio: HTMLAudioElement, wav: Uint8Array): string {
  const old = urls.get(audio);
  if (old) URL.revokeObjectURL(old);
  const url = URL.createObjectURL(new Blob([wav as Uint8Array<ArrayBuffer>], { type: 'audio/wav' }));
  urls.set(audio, url);
  audio.src = url;
  return url;
}

async function setSource(samples: Float32Array, sampleRate: number, name: string): Promise<void> {
  source = { samples, sampleRate, name };
  play(origAudio, encodeWav(samples, sampleRate, 'pcm16'));
  const info = `${name}: ${(samples.length / sampleRate).toFixed(2)} s @ ${sampleRate} Hz`;
  srcInfo.textContent = `${info}, median f0 …`;
  processBtn.disabled = false;
  setStatus('');
  const { f0 } = await run<'analyze'>({ kind: 'analyze', samples, sampleRate });
  if (source.samples === samples) srcInfo.textContent = `${info}, median f0 ${Number.isFinite(f0) ? `${f0.toFixed(1)} Hz` : 'n/a'}`;
}

/** WAV (RIFF/RF64) goes through the library's decoder; other formats through the browser's. */
async function decodeFile(buf: ArrayBuffer): Promise<{ samples: Float32Array; sampleRate: number }> {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(4, buf.byteLength)));
  if (magic === 'RIFF' || magic === 'RF64') {
    const w = decodeWav(buf);
    return { samples: toMono(w.channels), sampleRate: w.sampleRate };
  }
  const ctx = new AudioContext();
  try {
    const ab = await ctx.decodeAudioData(buf);
    const chans: Float32Array[] = [];
    for (let c = 0; c < ab.numberOfChannels; c++) chans.push(ab.getChannelData(c));
    return { samples: toMono(chans), sampleRate: ab.sampleRate };
  } finally {
    void ctx.close();
  }
}

async function loadFile(f: File): Promise<void> {
  setStatus(`Decoding ${f.name}…`);
  try {
    const d = await decodeFile(await f.arrayBuffer());
    await setSource(d.samples, d.sampleRate, f.name);
  } catch (e: unknown) {
    setStatus(`Could not decode ${f.name}: ${errorText(e)}`, 'error');
  }
}

function useSynth(): void {
  const vib = vibrato.checked;
  const s = synthVoice({ sampleRate: 44100, f0: vib ? 220 : 150, vibratoDepth: vib ? 0.03 : 0 });
  void setSource(s.signal, s.sampleRate, vib ? 'synthetic /a/ 220 Hz ±3 %' : 'synthetic /a/ 150 Hz').catch((e: unknown) =>
    setStatus(errorText(e), 'error'),
  );
}

async function processSource(): Promise<void> {
  if (!source) return;
  const src = source;
  const method = methodSel.value as PitchShiftMethod;
  const st = Number(stSlider.value);
  const limitS = Number(limitInput.value);
  const samples =
    limitS > 0 && src.samples.length > limitS * src.sampleRate ? src.samples.subarray(0, Math.round(limitS * src.sampleRate)) : src.samples;
  const secs = samples.length / src.sampleRate;
  processBtn.disabled = true;
  busy.hidden = false;
  setStatus(`Processing ${secs.toFixed(1)} s with ${method}…`);
  try {
    const r = await run<'shift'>({ kind: 'shift', samples, sampleRate: src.sampleRate, semitones: st, method });
    const wav = encodeWav(r.output, src.sampleRate, 'pcm16');
    download.href = play(procAudio, wav);
    const base = src.name.replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
    download.download = `${base}_${method}_${st >= 0 ? '+' : ''}${st}st.wav`;
    download.hidden = false;
    timing.textContent =
      `${method}, ${st > 0 ? '+' : ''}${st} st: ${r.ms.toFixed(0)} ms for ${secs.toFixed(2)} s ` +
      `(${(r.ms / secs).toFixed(0)} ms per second of audio). Output median f0 ${Number.isFinite(r.f0) ? `${r.f0.toFixed(1)} Hz` : 'n/a'}` +
      (r.peak > 0.999 ? `; peak ${r.peak.toFixed(2)} normalised.` : '.');
    setStatus('');
  } catch (e: unknown) {
    setStatus(`Error: ${errorText(e)}`, 'error');
  } finally {
    processBtn.disabled = false;
    busy.hidden = true;
  }
}
