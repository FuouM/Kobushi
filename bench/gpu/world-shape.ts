/**
 * world-shape.ts — the fixed sizes of the WORLD graphs, shared by the tables
 * (bench/gpu/tables.ts, which hands them to bench/gpu/world_graphs.py) and
 * the code that feeds the graphs (bench/gpu/world.ts).
 */

/** WORLD's frame period in the bench, ms (worldShift's default). */
export const WORLD_FRAME_MS = 5;
/** The highest f0 the graphs' smoothing reaches (Harvest's ceiling is 800 Hz). */
export const WORLD_F0_CAP = 1000;
/** Pulses per synthesis run. */
export const WORLD_PULSES = 4096;
/**
 * Pulses per run of the small synthesis graph, which takes a signal's last
 * (or only) run when that many are left: two thirds of the bench's shifts
 * have no more pulses, and a run's time goes with its pulse count.
 */
export const WORLD_PULSES_SMALL = 2048;
/**
 * Classes of the overlap-add: pulse p goes to class p mod WORLD_CLASSES, and
 * the responses of one class must not overlap.
 */
export const WORLD_CLASSES = 128;
