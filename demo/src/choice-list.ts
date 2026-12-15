/**
 * Single-choice list (ARIA listbox) with a details panel for the selected item.
 * TODO(soulwindow): no list primitive upstream yet; move this up when one exists.
 */

import type { AlgorithmInfo } from './algorithms.ts';

export interface ChoiceList<T extends string> {
  el: HTMLDivElement;
  readonly value: T;
}

export function choiceList<T extends string>(opts: {
  ariaLabel: string;
  items: readonly T[];
  info: Record<T, AlgorithmInfo>;
  value: T;
  onChange: (value: T) => void;
}): ChoiceList<T> {
  let value = opts.value;
  const list = document.createElement('div');
  list.className = 'kb-choice-list';
  list.setAttribute('role', 'listbox');
  list.setAttribute('aria-label', opts.ariaLabel);
  list.tabIndex = 0;

  const details = document.createElement('div');
  details.className = 'kb-choice-info';
  details.setAttribute('aria-live', 'polite');

  const options = opts.items.map((item) => {
    const o = document.createElement('div');
    o.className = 'kb-choice-option';
    o.setAttribute('role', 'option');
    o.id = `kb-choice-${opts.ariaLabel.replace(/\W+/g, '-')}-${item}`;
    const name = document.createElement('span');
    name.className = 'kb-choice-name';
    name.textContent = opts.info[item].label;
    const tag = document.createElement('span');
    tag.className = 'kb-choice-tag';
    tag.textContent = opts.info[item].tag;
    o.append(name, tag);
    o.addEventListener('click', () => select(item, true));
    list.append(o);
    return o;
  });

  function renderDetails(): void {
    const i = opts.info[value];
    const row = (k: string, v: string) => {
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      return [dt, dd];
    };
    const title = document.createElement('div');
    title.className = 'kb-choice-title';
    title.textContent = i.label;
    const summary = document.createElement('p');
    summary.textContent = i.summary;
    const dl = document.createElement('dl');
    dl.append(...row('Good at', i.pros), ...row('Weak at', i.cons), ...i.stats.flatMap(([k, v]) => row(k, v)), ...row('Source', i.source));
    details.replaceChildren(title, summary, dl);
  }

  function select(item: T, notify: boolean): void {
    const changed = item !== value;
    value = item;
    opts.items.forEach((it, k) => options[k].setAttribute('aria-selected', String(it === value)));
    const cur = options[opts.items.indexOf(value)];
    list.setAttribute('aria-activedescendant', cur.id);
    if (notify) cur.scrollIntoView({ block: 'nearest' });
    renderDetails();
    if (notify && changed) opts.onChange(value);
  }

  list.addEventListener('keydown', (ev) => {
    const k = opts.items.indexOf(value);
    const next =
      ev.key === 'ArrowDown' ? Math.min(opts.items.length - 1, k + 1)
      : ev.key === 'ArrowUp' ? Math.max(0, k - 1)
      : ev.key === 'Home' ? 0
      : ev.key === 'End' ? opts.items.length - 1
      : -1;
    if (next < 0) return;
    ev.preventDefault();
    select(opts.items[next], true);
  });

  select(value, false);
  const el = document.createElement('div');
  el.className = 'kb-choice';
  el.append(list, details);
  return {
    el,
    get value() {
      return value;
    },
  };
}
