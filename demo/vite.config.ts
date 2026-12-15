import { defineConfig } from 'vite';
import { soulwindow } from 'soulwindow/vite';
import { SW_OPTIONS } from './src/sw-options.ts';

export default defineConfig({
  // Relative asset URLs, so the build works under the GitHub Pages sub-path.
  base: './',
  plugins: [soulwindow(SW_OPTIONS)],
  // The demo imports the library straight from ../src.
  server: { fs: { allow: ['..'] } },
  worker: { format: 'es' },
});
