/**
 * bench/corpora/index.ts — the benchmark corpora and `npm run bench:fetch`.
 *
 *   npm run bench:fetch -- <ptdb|vctk|vocalset|vocadito|all> [--cache <dir>] [--force]
 *
 * Downloads only the subset each corpus module picks (range requests into the
 * remote ZIPs), prepares the clips (prepare.ts) and prints what it used. A
 * corpus whose manifest and clip files are complete is skipped; `--force`
 * rebuilds it (raw members already on disk are reused when their size
 * matches). Cache: see remote.ts (`--cache`, KOBUSHI_DATASETS,
 * `.scratch/datasets`). Never commit the cache.
 *
 * | corpus    | kind     | licence      | reference f0            |
 * |-----------|----------|--------------|-------------------------|
 * | ptdb      | speech   | ODbL / DbCL  | laryngograph (RAPT)     |
 * | vctk      | speech   | CC BY 4.0    | –                       |
 * | vocalset  | singing  | CC BY 4.0    | –                       |
 * | vocadito  | singing  | CC BY 4.0    | manual annotation       |
 * | synthetic | synth    | –            | exact (synthVoice)      |
 * | teto      | singing  | see README   | – (test fixture)        |
 */

import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Clip } from '../types.ts';
import { syntheticClips, tetoClips } from '../dataset.ts';
import { cacheRoot, dirSize, formatBytes } from './remote.ts';
import { loadPrepared, readManifest, type Manifest } from './prepare.ts';
import { fetchPtdb } from './ptdb.ts';
import { fetchVctk } from './vctk.ts';
import { fetchVocalset } from './vocalset.ts';
import { fetchVocadito } from './vocadito.ts';

type Fetcher = (dir: string, log: (s: string) => void) => Promise<Manifest>;

/** Corpora that are downloaded and prepared. */
export const REMOTE_CORPORA: Record<string, Fetcher> = {
  ptdb: fetchPtdb,
  vctk: fetchVctk,
  vocalset: fetchVocalset,
  vocadito: fetchVocadito,
};

/** Every named corpus, in report order, with the line the report prints for it. */
export const CORPUS_INFO: Record<string, string> = {
  ptdb: 'PTDB-TUG (Pirker et al. 2011), read speech, laryngograph reference f0 — ODbL 1.0 / DbCL 1.0',
  vctk: 'CSTR VCTK 0.92 (Yamagishi et al. 2019), multi-speaker read speech — CC BY 4.0',
  vocalset: 'VocalSet (Wilkins et al. 2018), singing techniques — CC BY 4.0',
  vocadito: 'vocadito (Bittner et al. 2021), solo singing, annotated f0 — CC BY 4.0',
  synthetic: 'synthVoice vowels, exact f0 (bench/dataset.ts)',
  teto: 'teto-apple test fixture, flat and sung takes (test/fixtures/teto-apple)',
};
export const CORPORA = Object.keys(CORPUS_INFO);

/** Disk budget for the whole cache. */
const BUDGET_BYTES = 10e9;

/** Clips of a named corpus (first `limit`). */
export function loadCorpus(name: string, cache: string, limit = Infinity): Clip[] {
  if (name === 'synthetic') return syntheticClips().slice(0, limit);
  if (name === 'teto') return tetoClips().slice(0, limit);
  if (!(name in REMOTE_CORPORA)) throw new Error(`unknown corpus ${name} (known: ${CORPORA.join(', ')})`);
  return loadPrepared(join(cache, name), name, limit);
}

function describe(m: Manifest, dir: string): string {
  const groups = new Map(m.clips.map((c) => [c.group, c.sex]));
  const f = [...groups.values()].filter((s) => s === 'F').length;
  const males = [...groups.values()].filter((s) => s === 'M').length;
  const seconds = m.clips.reduce((a, c) => a + c.seconds, 0);
  const rates = [...new Set(m.clips.map((c) => c.sampleRate))].join('/');
  const sexes = f + males ? ` (${f} F, ${males} M)` : '';
  const refs = m.clips.filter((c) => c.ref).length;
  return (
    `${m.corpus}: ${m.clips.length} clips, ${groups.size} speakers/singers${sexes}, ${seconds.toFixed(1)} s at ${rates} Hz, ` +
    `${refs} with reference f0, ${formatBytes(dirSize(dir))} on disk\n  source ${m.url}`
  );
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const flag = (name: string) => {
    const i = argv.indexOf(`--${name}`);
    return i >= 0 ? argv[i + 1] : undefined;
  };
  const cache = cacheRoot(flag('cache'));
  const force = argv.includes('--force');
  const wanted = argv.filter((a, i) => !a.startsWith('--') && argv[i - 1] !== '--cache');
  const names = wanted.length === 0 || wanted.includes('all') ? Object.keys(REMOTE_CORPORA) : wanted;
  for (const n of names) if (!(n in REMOTE_CORPORA)) throw new Error(`unknown corpus ${n} (fetchable: ${Object.keys(REMOTE_CORPORA).join(', ')}, all)`);
  console.log(`cache ${cache}`);
  for (const name of names) {
    const dir = join(cache, name);
    let m = force ? undefined : readManifest(dir);
    if (m) {
      console.log(`${name}: cached`);
    } else {
      const t0 = performance.now();
      console.log(`${name}: fetching`);
      m = await REMOTE_CORPORA[name](dir, console.log);
      console.log(`  prepared in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    }
    console.log(describe(m, dir));
  }
  const total = dirSize(cache);
  console.log(`total under ${cache}: ${formatBytes(total)} (budget ${formatBytes(BUDGET_BYTES)})`);
  if (total > BUDGET_BYTES) throw new Error('dataset cache is over the 10 GB budget');
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
