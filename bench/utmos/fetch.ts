/**
 * fetch.ts — create the UTMOS weights for bench/utmos (≈ 410 MB, never
 * committed) by running bench/utmos/export.py, which downloads SpeechMOS
 * `utmos22_strong` through torch.hub and converts it.
 *
 *   node --experimental-strip-types bench/utmos/fetch.ts [--python <exe>] [--out <dir>] [--force]
 *
 * The interpreter (with torch and torchaudio) comes from --python, else the
 * KOBUSHI_PYTHON environment variable, else `python`. --out defaults to
 * .scratch/models/utmos22; an existing manifest there is kept unless --force.
 */

import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_MODEL_DIR } from './index.ts';

const args = process.argv.slice(2);
const opt = (name: string): string | undefined => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const python = opt('--python') ?? process.env.KOBUSHI_PYTHON ?? 'python';
const out = opt('--out') ?? DEFAULT_MODEL_DIR;

if (existsSync(join(out, 'manifest.json')) && !args.includes('--force')) {
  console.log(`UTMOS weights already in ${out} (--force to rebuild)`);
} else {
  const script = fileURLToPath(new URL('./export.py', import.meta.url));
  const r = spawnSync(python, [script, '--out', out], { stdio: 'inherit' });
  if (r.error) throw r.error;
  if (r.status !== 0) process.exitCode = r.status ?? 1;
}
