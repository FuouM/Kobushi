/** SoulWindow's list box with a details panel for the selected item. */

import { factList, listBox } from 'soulwindow/vanilla';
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

  const title = document.createElement('div');
  title.className = 'kb-choice-title';
  const summary = document.createElement('p');
  const facts = factList({});
  const details = document.createElement('div');
  details.className = 'kb-choice-info';
  details.setAttribute('aria-live', 'polite');
  details.append(title, summary, facts);

  function renderDetails(): void {
    const i = opts.info[value];
    title.textContent = i.label;
    summary.textContent = i.summary;
    facts.setItems([['Good at', i.pros], ['Weak at', i.cons], ...i.stats, ['Source', i.source]]);
  }

  const list = listBox<T>({
    ariaLabel: opts.ariaLabel,
    class: 'kb-choice-list',
    items: opts.items.map((item) => ({ value: item, label: opts.info[item].label, meta: opts.info[item].tag })),
    value,
    onSelect: (item) => {
      value = item;
      renderDetails();
      opts.onChange(item);
    },
  });

  renderDetails();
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
