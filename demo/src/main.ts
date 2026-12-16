/**
 * Kobushi demo: starts with the bundled sample (Kasane Teto, one lyric sung
 * flat on C4 and to the melody) retuned onto the melody. Drag notes in the
 * pitch view to change the melody; the take is re-rendered in a Web Worker.
 * Any audio file or a synthetic vowel can be loaded instead. Nothing leaves
 * the page.
 */

import 'bootstrap-icons/font/bootstrap-icons.css';
import 'soulwindow/css';
import 'soulwindow/css/pro/daw.css';
import './app.css';
import { createSoulWindow, readTokens } from 'soulwindow/runtime';
import * as v from 'soulwindow/vanilla';
import {
  synthVoice,
  decodeWav,
  encodeWav,
  toMono,
  PITCH_SHIFT_METHODS,
  F0_METHODS,
  type F0Method,
  type PitchShiftMethod,
} from '../../src/index.ts';
import { transcribe, type Note, type Notes } from './notes.ts';
import type { PitchFrames, ShiftTarget, WorkerRequest, WorkerResponse } from './protocol.ts';
import { createPitchView } from './pitch-view.ts';
import { METHOD_INFO, F0_INFO } from './algorithms.ts';
import { choiceList } from './choice-list.ts';
import { methodOptionsPanel } from './method-options.ts';
import { SW_OPTIONS } from './sw-options.ts';
import flatTakeUrl from '../../test/fixtures/teto-apple/flat-c4.wav?url';
import sungTakeUrl from '../../test/fixtures/teto-apple/sung.wav?url';
import melodyJson from '../../test/fixtures/teto-apple/melody.json';

const sw = createSoulWindow(SW_OPTIONS);
const MELODY: Notes = melodyJson;

// ── Worker ────────────────────────────────────────────────────────────────

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const pending = new Map<number, (r: WorkerResponse) => void>();
let nextId = 1;
worker.addEventListener('message', (ev: MessageEvent<WorkerResponse>) => {
  pending.get(ev.data.id)?.(ev.data);
  pending.delete(ev.data.id);
});

/** Sends a copy of the samples (the source stays playable and reusable). */
function run<K extends WorkerRequest['kind']>(
  req: Omit<Extract<WorkerRequest, { kind: K }>, 'id'>,
): Promise<Extract<WorkerResponse, { kind: K }>> {
  const id = nextId++;
  const samples = req.samples.slice();
  const { promise, resolve, reject } = Promise.withResolvers<Extract<WorkerResponse, { kind: K }>>();
  // The worker answers each id with its request's kind, or 'error'.
  pending.set(id, (r) => (r.kind === 'error' ? reject(new Error(r.message)) : resolve(r as Extract<WorkerResponse, { kind: K }>)));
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
function settingsRow(label: string, control: HTMLElement): HTMLDivElement {
  return h(
    'div',
    { className: 'ds-settings-row' },
    h('div', { className: 'ds-settings-row-label' }, h('div', { className: 'ds-label' }, label)),
    h('div', { className: 'ds-settings-row-control' }, control),
  );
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

const header = h(
  'header',
  { className: 'kb-header' },
  h(
    'div',
    { className: 'kb-head-text' },
    h('h1', { className: 'kb-title' }, 'Kobushi'),
    h('p', { className: 'ds-muted kb-sub' }, 'Voice pitch shifting with classic algorithms, in plain TypeScript. Everything runs in this page.'),
  ),
  themeSwitch,
);

// ── Source ────────────────────────────────────────────────────────────────

const fileInput = h('input', { type: 'file', accept: 'audio/*,.wav', hidden: true });
fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  if (f) void loadFile(f);
  fileInput.value = '';
});
const vibrato = h('input', { type: 'checkbox', className: 'sw-check-input' });
const srcInfo = h('div', { className: 'ds-muted kb-info' }, 'No source loaded.');

const sourceBox = v.groupBox({ title: 'Source', icon: 'mic' });
sourceBox.body.append(
  h(
    'div',
    { className: 'sw-row sw-wrap sw-gap-3' },
    v.button({ text: 'Teto: flat C4', icon: 'mic', onClick: () => void loadTeto(true) }),
    v.button({ text: 'Teto: sung', icon: 'music-note-beamed', onClick: () => void loadTeto(false) }),
    v.button({ text: 'Open file…', icon: 'folder2-open', onClick: () => fileInput.click() }),
  ),
  h(
    'div',
    { className: 'sw-row sw-wrap sw-gap-3' },
    v.button({ text: 'Synthetic vowel', icon: 'soundwave', onClick: useSynth }),
    h('label', { className: 'sw-check' }, vibrato, h('span', { className: 'sw-check-text' }, '220 Hz ±3 % vibrato')),
  ),
  fileInput,
  srcInfo,
  h('div', { className: 'ds-muted' }, 'You can also drop an audio file anywhere on the page.'),
);

// ── Shift ─────────────────────────────────────────────────────────────────

const methodList = choiceList<PitchShiftMethod>({
  ariaLabel: 'Pitch shifter',
  items: PITCH_SHIFT_METHODS,
  info: METHOD_INFO,
  value: 'psola',
  onChange: (m) => {
    optionsPanel.setMethod(m);
    autoRender();
  },
});
const optionsPanel = methodOptionsPanel(() => autoRender());
optionsPanel.setMethod('psola');
const f0List = choiceList<F0Method | 'default'>({
  ariaLabel: 'Pitch tracker',
  items: ['default', ...F0_METHODS],
  info: F0_INFO,
  value: 'default',
  onChange: () => autoRender(),
});

let targetKind: ShiftTarget['kind'] = 'melody';
const targetSwitch = v.segmented<ShiftTarget['kind']>({
  value: targetKind,
  ariaLabel: 'Target',
  options: [
    { value: 'melody', icon: 'music-note-list', text: 'Melody' },
    { value: 'semitones', icon: 'arrows-vertical', text: 'Fixed shift' },
  ],
  onChange: (k) => {
    targetKind = k;
    syncTarget();
    autoRender();
  },
});
const targetRow = settingsRow('Target', targetSwitch);

const stSlider = h('input', { type: 'range', min: '-12', max: '12', step: '1', value: '5', className: 'daw-range kb-range' });
const stLabel = h('span', { className: 'kb-st' });
stSlider.addEventListener('input', () => {
  syncTarget();
});
stSlider.addEventListener('change', () => autoRender());
const semitoneRow = settingsRow('Semitones', h('div', { className: 'sw-row sw-gap-3 kb-st-row' }, stSlider, stLabel));

const limitInput = h('input', { type: 'number', min: '0', step: '5', value: '30', className: 'input-field kb-limit' });
let autoOn = true;
const autoToggle = v.toggle({ checked: autoOn, label: 'Re-render on every change', onChange: (on) => (autoOn = on) });

const processBtn = v.button({ text: 'Render', icon: 'play-fill', variant: 'primary', disabled: true, onClick: () => void render() });
const busy = v.progressBar({ ariaLabel: 'Rendering', class: 'kb-busy' });
busy.hidden = true;
const statusSlot = h('div');
const timing = h('div', { className: 'ds-muted kb-timing' });

const shiftBox = v.groupBox({ title: 'Shift', icon: 'sliders' });
shiftBox.body.append(
  targetRow,
  semitoneRow,
  settingsRow('Render at most', h('div', { className: 'sw-row sw-gap-3' }, limitInput, h('span', { className: 'ds-muted' }, 's (0 = all)'))),
  h('div', { className: 'sw-row sw-gap-3 kb-render-row' }, processBtn, autoToggle, busy),
  statusSlot,
);

// ── Pitch view + players ──────────────────────────────────────────────────

const view = createPitchView({
  onNotesChange: (notes) => {
    if (!source?.melody) return;
    undoStack.push(source.melody.notes);
    redoStack.length = 0;
    setNotes(notes);
  },
  onShiftChange: (st) => {
    stSlider.value = String(st);
    syncTarget();
    autoRender();
  },
  onSeek: (t) => {
    for (const a of players) a.currentTime = Math.min(t, Number.isFinite(a.duration) ? a.duration : t);
    view.setPlayhead(t);
  },
  status: timing,
});
const applyColors = () => view.setColors(readTokens('--tl-'));
sw.subscribe((s) => {
  themeSwitch.set(s.themePref);
  // The theme's CSS applies on the next frame.
  requestAnimationFrame(applyColors);
});

const origAudio = h('audio', { controls: true, className: 'kb-audio' });
const procAudio = h('audio', { controls: true, className: 'kb-audio' });
const refAudio = h('audio', { controls: true, className: 'kb-audio', src: sungTakeUrl });
const players = [origAudio, procAudio, refAudio];
const playerCards = new Map<HTMLAudioElement, HTMLDivElement>();
const player = (label: string, key: string, audio: HTMLAudioElement) => {
  const card = h(
    'div',
    { className: 'kb-player', title: `Click or press ${key} to make this the player Space controls` },
    h('div', { className: 'kb-player-head' }, h('span', { className: 'ds-label' }, label), h('span', { className: 'kb-player-state ds-muted' }, key)),
    audio,
  );
  card.addEventListener('pointerdown', () => setActive(audio));
  playerCards.set(audio, card);
  return card;
};
const sourceCard = player('Source', '1', origAudio);
const outputCard = player('Output', '2', procAudio);
const refPlayer = player('Sung take (reference)', '3', refAudio);
const download = h('a', { className: 'win-button', hidden: true }, v.iconText('download', 'Download WAV'));

// Note edits (drag, split, merge) of the current source; cleared with a new source.
const undoStack: Note[][] = [];
const redoStack: Note[][] = [];
const undoBtn = v.button({ icon: 'arrow-counterclockwise', title: 'Undo note edit (Ctrl+Z)', disabled: true, onClick: () => stepHistory(undoStack, redoStack) });
const redoBtn = v.button({ icon: 'arrow-clockwise', title: 'Redo note edit (Ctrl+Shift+Z)', disabled: true, onClick: () => stepHistory(redoStack, undoStack) });

/** Show and render `notes` as the current source's notes. */
function setNotes(notes: Note[]): void {
  source!.melody = { ...source!.melody!, notes };
  undoBtn.disabled = undoStack.length === 0;
  redoBtn.disabled = redoStack.length === 0;
  syncTarget();
  autoRender();
}

/** Undo (from = undo stack) or redo (from = redo stack): the current notes go onto the other stack. */
function stepHistory(from: Note[][], to: Note[][]): void {
  const notes = from.pop();
  if (!notes || !source?.melody) return;
  to.push(source.melody.notes);
  setNotes(notes);
}

const viewBox = v.groupBox({ title: 'Pitch', icon: 'graph-up', actions: [undoBtn, redoBtn, download] });
viewBox.body.append(
  view.root,
  h('div', { className: 'kb-players' }, sourceCard, outputCard, refPlayer),
);

// The active player is the one Space controls and the playhead follows; it is
// highlighted. It changes when a player starts, is clicked, or with keys 1–3.
let activeAudio: HTMLAudioElement = procAudio;
function setActive(a: HTMLAudioElement): void {
  if (a !== activeAudio) {
    activeAudio.pause();
    activeAudio = a;
    view.setPlayhead(a.currentTime);
  }
  for (const [audio, card] of playerCards) {
    card.classList.toggle('kb-player-active', audio === a);
    card.classList.toggle('kb-player-playing', audio === a && !audio.paused);
  }
}
for (const a of players) {
  a.addEventListener('play', () => {
    for (const b of players) if (b !== a) b.pause();
    setActive(a);
    requestAnimationFrame(tick);
  });
  a.addEventListener('pause', () => {
    view.setPlayhead(a.currentTime);
    setActive(activeAudio);
  });
}
setActive(procAudio);

// Space plays / pauses the active player; 1–3 pick it. Ignored while typing in
// a field. Handled in the capture phase and cancelled, so a focused player or
// button does not act on the key as well (or instead).
window.addEventListener('keydown', (ev) => {
  const t = ev.target;
  if (t instanceof HTMLSelectElement || t instanceof HTMLTextAreaElement) return;
  if (t instanceof HTMLInputElement && !['checkbox', 'radio', 'range', 'button'].includes(t.type)) return;
  if (t instanceof HTMLElement && t.isContentEditable) return;
  // Ctrl+Z undo, Ctrl+Shift+Z / Ctrl+Y redo (⌘ on macOS); held keys repeat.
  if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && (ev.code === 'KeyZ' || ev.code === 'KeyY')) {
    ev.preventDefault();
    if (ev.code === 'KeyY' || ev.shiftKey) stepHistory(redoStack, undoStack);
    else stepHistory(undoStack, redoStack);
    return;
  }
  if (ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const pick = ['Digit1', 'Digit2', 'Digit3'].indexOf(ev.code);
  if (pick >= 0 && !playerCards.get(players[pick])!.hidden) {
    const wasPlaying = !activeAudio.paused;
    const at = activeAudio.currentTime;
    setActive(players[pick]);
    if (wasPlaying && activeAudio.src) {
      activeAudio.currentTime = at;
      void activeAudio.play();
    }
    ev.preventDefault();
    return;
  }
  if (ev.code !== 'Space' || !activeAudio.src) return;
  ev.preventDefault();
  if (activeAudio.paused) void activeAudio.play();
  else activeAudio.pause();
}, { capture: true });

function tick(): void {
  if (activeAudio.paused) return;
  view.setPlayhead(activeAudio.currentTime);
  requestAnimationFrame(tick);
}

const footer = h(
  'p',
  { className: 'ds-muted kb-footer' },
  'Sources for each method and tracker are listed in its details. Ports: WORLD (M. Morise, BSD-3), Signalsmith Stretch ' +
    '(Signalsmith Audio, MIT), SwiftF0 model (L. Nieradzik, MIT); see THIRD_PARTY_NOTICES.md. Sample voice: Kasane Teto. ',
  h('a', { href: 'https://github.com/FuouM/Kobushi' }, 'Source on GitHub'),
);

// Algorithms: one tab each for the shifter, its options and the tracker (`.ds-subtabs` markup).
const algoTabs: { id: string; text: string; icon: string; panel: HTMLElement }[] = [
  { id: 'shifter', text: 'Shifter', icon: 'soundwave', panel: methodList.el },
  { id: 'options', text: 'Options', icon: 'sliders2', panel: optionsPanel.el },
  { id: 'tracker', text: 'Tracker', icon: 'graph-up', panel: f0List.el },
];
const tabRow = h('div', { className: 'ds-subtabs-left' });
tabRow.setAttribute('role', 'tablist');
tabRow.setAttribute('aria-label', 'Algorithms');
const tabButtons = algoTabs.map((t) => {
  const b = h('button', { type: 'button', className: 'win-button ds-subtab', id: `kb-tab-${t.id}` }, v.iconText(t.icon, t.text));
  b.setAttribute('role', 'tab');
  b.setAttribute('aria-controls', `kb-panel-${t.id}`);
  t.panel.id = `kb-panel-${t.id}`;
  t.panel.setAttribute('role', 'tabpanel');
  t.panel.setAttribute('aria-labelledby', b.id);
  b.addEventListener('click', () => selectTab(t.id));
  tabRow.append(b);
  return b;
});
function selectTab(id: string): void {
  algoTabs.forEach((t, i) => {
    const on = t.id === id;
    tabButtons[i].classList.toggle('active', on);
    tabButtons[i].setAttribute('aria-selected', String(on));
    tabButtons[i].tabIndex = on ? 0 : -1;
    t.panel.hidden = !on;
  });
}
tabRow.addEventListener('keydown', (ev) => {
  const step = ev.key === 'ArrowRight' ? 1 : ev.key === 'ArrowLeft' ? -1 : 0;
  if (step === 0) return;
  ev.preventDefault();
  const i = (tabButtons.findIndex((b) => b.classList.contains('active')) + step + algoTabs.length) % algoTabs.length;
  selectTab(algoTabs[i].id);
  tabButtons[i].focus();
});
selectTab('shifter');

const algoBox = v.groupBox({ title: 'Algorithms', icon: 'cpu', class: 'kb-algo-box' });
algoBox.body.append(h('div', { className: 'ds-subtabs' }, tabRow), ...algoTabs.map((t) => t.panel));

const main = h(
  'main',
  { className: 'kb-main' },
  header,
  h('div', { className: 'kb-stage' }, viewBox.root, footer),
  h('aside', { className: 'kb-side' }, sourceBox.root, shiftBox.root, algoBox.root),
);
document.getElementById('app')!.append(main);
applyColors();

// Drop a file anywhere.
document.addEventListener('dragover', (ev) => {
  ev.preventDefault();
  main.classList.add('kb-dragging');
});
document.addEventListener('dragleave', (ev) => {
  if (ev.relatedTarget === null) main.classList.remove('kb-dragging');
});
document.addEventListener('drop', (ev) => {
  ev.preventDefault();
  main.classList.remove('kb-dragging');
  const f = ev.dataTransfer?.files[0];
  if (f) void loadFile(f);
});

// ── State ─────────────────────────────────────────────────────────────────

let source: { id: number; samples: Float32Array; sampleRate: number; name: string; melody?: Notes } | null = null;
let sourceCount = 0;
let referencePitch: PitchFrames | null = null;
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

const melodyMode = () => source?.melody !== undefined && targetKind === 'melody';

/** Show the controls and the view's target for the current mode. */
function syncTarget(): void {
  const st = Number(stSlider.value);
  stLabel.textContent = `${st > 0 ? '+' : ''}${st} st`;
  targetRow.hidden = source?.melody === undefined;
  semitoneRow.hidden = melodyMode();
  view.update({ melody: melodyMode() ? source!.melody! : null, shift: melodyMode() ? null : st });
}

function markStale(): void {
  view.update({ outputStale: true });
}

/** `melody`: the bundled melody (with the sung take as reference); other sources get notes transcribed from their pitch. */
async function setSource(samples: Float32Array, sampleRate: number, name: string, melody?: Notes): Promise<void> {
  source = { id: ++sourceCount, samples, sampleRate, name, melody };
  undoStack.length = 0;
  redoStack.length = 0;
  undoBtn.disabled = true;
  redoBtn.disabled = true;
  procAudio.removeAttribute('src');
  download.hidden = true;
  refPlayer.hidden = !melody;
  if (refPlayer.hidden && activeAudio === refAudio) setActive(procAudio);
  play(origAudio, encodeWav(samples, sampleRate, 'pcm16'));
  const info = `${name}: ${(samples.length / sampleRate).toFixed(2)} s @ ${sampleRate} Hz`;
  srcInfo.textContent = `${info}, median f0 …`;
  processBtn.disabled = false;
  setStatus('');
  timing.textContent = '';
  view.update({
    duration: samples.length / sampleRate,
    sampleRate,
    source: { samples, sampleRate },
    sourcePitch: null,
    reference: melody ? referencePitch : null,
    output: null,
    outputPitch: null,
    outputStale: false,
  });
  syncTarget();
  view.setPlayhead(null);
  const a = await run<'analyze'>({ kind: 'analyze', samples, sampleRate });
  if (source.samples !== samples) return;
  srcInfo.textContent = `${info}, median f0 ${Number.isFinite(a.f0) ? `${a.f0.toFixed(1)} Hz` : 'n/a'}`;
  view.update({ sourcePitch: a.pitch });
  if (!melody) {
    source.melody = transcribe(a.pitch, sampleRate, name);
    syncTarget();
    // The bundled melody's take is rendered by loadTeto; any other source as soon as its notes exist.
    autoRender();
  }
  if (melody && !referencePitch) {
    const res = await fetch(sungTakeUrl);
    const w = decodeWav(await res.arrayBuffer());
    referencePitch = (await run<'analyze'>({ kind: 'analyze', samples: toMono(w.channels), sampleRate: w.sampleRate })).pitch;
    if (source.samples === samples) view.update({ reference: referencePitch });
  }
}

/** WAV goes through the library's decoder; other formats through the browser's. */
async function decodeFile(buf: ArrayBuffer): Promise<{ samples: Float32Array; sampleRate: number }> {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(4, buf.byteLength)));
  if (magic === 'RIFF') {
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

/** The bundled sample. The flat take carries the melody (aligned to its timing). */
async function loadTeto(flat: boolean): Promise<void> {
  const name = flat ? 'Teto, flat C4' : 'Teto, sung';
  setStatus(`Loading ${name}…`);
  try {
    const res = await fetch(flat ? flatTakeUrl : sungTakeUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const w = decodeWav(await res.arrayBuffer());
    await setSource(toMono(w.channels), w.sampleRate, name, flat ? MELODY : undefined);
    if (flat) await render();
  } catch (e: unknown) {
    setStatus(`Could not load ${name}: ${errorText(e)}`, 'error');
  }
}

function useSynth(): void {
  const vib = vibrato.checked;
  const s = synthVoice({ sampleRate: 44100, f0: vib ? 220 : 150, vibratoDepth: vib ? 0.03 : 0 });
  void setSource(s.signal, s.sampleRate, vib ? 'synthetic /a/ 220 Hz ±3 %' : 'synthetic /a/ 150 Hz').catch((e: unknown) =>
    setStatus(errorText(e), 'error'),
  );
}

// ── Rendering ─────────────────────────────────────────────────────────────

let rendering = false;
let rerender = false;

function autoRender(): void {
  if (!source) return;
  markStale();
  if (autoOn) void render();
}

async function render(): Promise<void> {
  if (!source) return;
  if (rendering) {
    rerender = true;
    return;
  }
  rendering = true;
  const src = source;
  const method = methodList.value;
  const st = Number(stSlider.value);
  const target: ShiftTarget = melodyMode() ? { kind: 'melody', melody: src.melody! } : { kind: 'semitones', semitones: st };
  const targetText = target.kind === 'melody' ? 'retuned to the melody' : `${st > 0 ? '+' : ''}${st} st`;
  const limitS = Number(limitInput.value);
  const samples =
    limitS > 0 && src.samples.length > limitS * src.sampleRate ? src.samples.subarray(0, Math.round(limitS * src.sampleRate)) : src.samples;
  const secs = samples.length / src.sampleRate;
  busy.hidden = false;
  try {
    const f0 = f0List.value;
    const settings = optionsPanel.settings();
    const variant = optionsPanel.describe();
    const r = await run<'shift'>({ kind: 'shift', sourceId: src.id, samples, sampleRate: src.sampleRate, target, method, f0, settings });
    if (source !== src) return;
    const wav = encodeWav(r.output, src.sampleRate, 'pcm16');
    const wasPlaying = !procAudio.paused;
    const at = procAudio.currentTime;
    download.href = play(procAudio, wav);
    if (wasPlaying) {
      procAudio.currentTime = at;
      void procAudio.play();
    }
    const base = src.name.replace(/[^\w.-]+/g, '_');
    const tag = settings.preset === 'default' ? '' : `-${settings.preset}`;
    download.download = `${base}_${method}${tag}_${target.kind === 'melody' ? 'melody' : `${st >= 0 ? '+' : ''}${st}st`}.wav`;
    download.hidden = false;
    view.update({ output: { samples: r.output, sampleRate: src.sampleRate }, outputPitch: r.pitch, outputStale: rerender });
    const renderedSecs = r.rendered / src.sampleRate;
    const work =
      r.rendered === samples.length
        ? `${r.ms.toFixed(0)} ms for ${secs.toFixed(2)} s (${(r.ms / secs).toFixed(0)} ms per second of audio)`
        : `re-rendered ${renderedSecs.toFixed(2)} of ${secs.toFixed(2)} s in ${r.ms.toFixed(0)} ms`;
    timing.textContent =
      `${method}${variant ? ` (${variant})` : ''}, ${targetText}: ${work}. ` +
      `Output median f0 ${Number.isFinite(r.f0) ? `${r.f0.toFixed(1)} Hz` : 'n/a'}` +
      (r.peak > 0.999 ? `; peak ${r.peak.toFixed(2)} normalised.` : '.');
    setStatus('');
  } catch (e: unknown) {
    setStatus(`Error: ${errorText(e)}`, 'error');
  } finally {
    rendering = false;
    busy.hidden = true;
    if (rerender) {
      rerender = false;
      void render();
    }
  }
}

void loadTeto(true);
