import type { SoulWindowOptions } from 'soulwindow/runtime';

/** Shared by the Vite plugin (pre-paint boot script) and the runtime controller. */
export const SW_OPTIONS: SoulWindowOptions = { storagePrefix: 'kobushi-', layout: 'auto' };
