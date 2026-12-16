# Reference WORLD code

A frozen copy of `src/world/` (common, harvest, cheaptrick, d4c, synthesis)
as it was before the WORLD speed-up (commit 00f1b15). `test/world-reference.test.ts`
runs it next to the current code and checks that the faster version gives the
same output: bit for bit where the arithmetic is unchanged, and within the
stated tolerances where the order of a sum or a window formula changed.

It is test-only code. Don't edit it, except to follow a rename in the
modules it imports from `src/`.
