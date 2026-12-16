/**
 * Options panel for the selected pitch shifter: a preset picker and one
 * control per option, built from the library's METHOD_OPTIONS / METHOD_PRESETS
 * tables. Settings are kept per method, so switching methods and back keeps
 * them. A control shows the preset's value when the preset sets one, else the
 * option's default; touching it overrides the preset for that option only.
 */

import { METHOD_OPTIONS, METHOD_PRESETS, OPTION_GROUP, type OptionSpec, type PitchShiftMethod } from '../../src/index.ts';
import type { MethodSettings } from './protocol.ts';

type Value = number | string | boolean;

interface State {
  preset: string;
  overrides: Record<string, Value>;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

function row(label: string, control: HTMLElement, help: string, changed: boolean): HTMLDivElement {
  const name = el('div', { className: 'ds-label', title: help }, label);
  if (changed) name.classList.add('kb-opt-changed');
  return el(
    'div',
    { className: 'ds-settings-row' },
    el('div', { className: 'ds-settings-row-label' }, name),
    el('div', { className: 'ds-settings-row-control' }, control),
  );
}

function powersOfTwo(min: number, max: number): number[] {
  const out: number[] = [];
  for (let v = 2 ** Math.ceil(Math.log2(min)); v <= max; v *= 2) out.push(v);
  return out;
}

function fmt(v: number): string {
  return Math.abs(v) >= 1e-3 || v === 0 ? String(Number(v.toPrecision(6))) : v.toExponential(1);
}

export interface MethodOptionsPanel {
  el: HTMLDivElement;
  /** Show the panel for this method. */
  setMethod(method: PitchShiftMethod): void;
  /** What the worker passes to pitchShift for the current method. */
  settings(): MethodSettings;
  /** Short text for the status line, e.g. "preset hi-res, 2 options changed". */
  describe(): string;
}

export function methodOptionsPanel(onChange: () => void): MethodOptionsPanel {
  const states = new Map<PitchShiftMethod, State>();
  let method: PitchShiftMethod = 'psola';
  const root = el('div', { className: 'kb-opts' });

  const state = (): State => {
    let s = states.get(method);
    if (!s) states.set(method, (s = { preset: 'default', overrides: {} }));
    return s;
  };

  /** The value the preset gives this option, if any. */
  const presetValue = (key: string): Value | undefined => {
    const p = METHOD_PRESETS[method].find((q) => q.name === state().preset);
    const group = p?.options[OPTION_GROUP[method]] as Record<string, Value> | undefined;
    return group?.[key];
  };

  function set(key: string, v: Value | undefined): void {
    const s = state();
    if (v === undefined) delete s.overrides[key];
    else s.overrides[key] = v;
    render();
    onChange();
  }

  function control(spec: OptionSpec): HTMLElement {
    const s = state();
    const shown = s.overrides[spec.key] ?? presetValue(spec.key) ?? spec.default;
    if (spec.kind === 'boolean') {
      const input = el('input', { type: 'checkbox', className: 'sw-check-input', checked: Boolean(shown) });
      input.addEventListener('change', () => set(spec.key, input.checked));
      return el('label', { className: 'sw-check' }, input, el('span', { className: 'sw-check-text' }, input.checked ? 'on' : 'off'));
    }
    if (spec.kind === 'choice' || (spec.kind === 'number' && spec.powerOfTwo)) {
      const select = el('select', { className: 'input-field kb-opt-select' });
      const values: string[] = spec.kind === 'choice' ? [...spec.choices] : powersOfTwo(spec.min, spec.max).map(String);
      if (shown === undefined) select.append(el('option', { value: '', selected: true }, 'auto'));
      for (const v of values) select.append(el('option', { value: v, selected: String(shown) === v }, v));
      select.addEventListener('change', () => set(spec.key, select.value === '' ? undefined : spec.kind === 'choice' ? select.value : Number(select.value)));
      return select;
    }
    const input = el('input', {
      type: 'number',
      className: 'input-field kb-opt-number',
      min: String(spec.min),
      max: String(spec.max),
      step: String(spec.step),
      placeholder: 'auto',
      value: shown === undefined ? '' : fmt(Number(shown)),
    });
    input.addEventListener('change', () => {
      const raw = input.value.trim();
      set(spec.key, raw === '' ? undefined : Number(raw));
    });
    const wrap = el('div', { className: 'sw-row sw-gap-3' }, input);
    if (spec.unit) wrap.append(el('span', { className: 'ds-muted' }, spec.unit));
    return wrap;
  }

  function render(): void {
    const s = state();
    const presets = METHOD_PRESETS[method];
    const preset = presets.find((p) => p.name === s.preset) ?? presets[0];
    const select = el('select', { className: 'input-field kb-opt-select', ariaLabel: 'Preset' });
    for (const p of presets) select.append(el('option', { value: p.name, selected: p.name === preset.name }, p.label));
    select.addEventListener('change', () => {
      s.preset = select.value;
      s.overrides = {};
      render();
      onChange();
    });
    const reset = el('button', { className: 'win-button', type: 'button', disabled: s.preset === 'default' && Object.keys(s.overrides).length === 0 }, 'Reset');
    reset.addEventListener('click', () => {
      s.preset = 'default';
      s.overrides = {};
      render();
      onChange();
    });
    const rows = METHOD_OPTIONS[method].map((spec) =>
      row(spec.label, control(spec), spec.description, spec.key in s.overrides || presetValue(spec.key) !== undefined),
    );
    root.replaceChildren(
      row('Preset', el('div', { className: 'sw-row sw-gap-3' }, select, reset), 'Named variants of this method.', false),
      el('p', { className: 'ds-muted kb-opt-preset' }, preset.description),
      ...rows,
      el('p', { className: 'ds-muted kb-opt-note' }, 'Hover an option for what it does. Highlighted options differ from the method’s default. Every setting keeps the length of the take.'),
    );
  }

  return {
    el: root,
    setMethod(m) {
      method = m;
      render();
    },
    settings() {
      const s = state();
      return { preset: s.preset, values: { ...s.overrides } };
    },
    describe() {
      const s = state();
      const n = Object.keys(s.overrides).length;
      const parts: string[] = [];
      if (s.preset !== 'default') parts.push(`preset ${s.preset}`);
      if (n) parts.push(`${n} option${n === 1 ? '' : 's'} changed`);
      return parts.join(', ');
    },
  };
}
