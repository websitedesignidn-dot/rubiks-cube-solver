# Rubik's Cube Solver

An original implementation of Herbert Kociemba's two-phase algorithm,
written from scratch for the make.fun `rubiks-cube-solver-01` competition.
It solves every scrambled 3x3x3 cube in a set as shortly as its node
budget allows, in the half-turn metric.

## How it works

A cube is kept as cubies (corner/edge permutation and orientation). Search
works on small integer coordinates derived from them:

- **Phase 1** — reach the subgroup G1 (all orientations 0, the four
  middle-slice edges in the slice): corner orientation (2187 values), edge
  orientation (2048), slice-edge positions (495).
- **Phase 2** — solve inside G1 with only U/D turns and half turns of
  R/L/F/B: corner permutation (40320), U/D-edge permutation (40320), slice
  permutation (24).

The search is IDA* with iterative deepening over the exact phase-1 depth
(d1 = 0, 1, 2, …): for every phase-1 path of length d1, a phase-2 IDA* runs
for d2 = d2min, d2min+1, …, so the first solution found for a phase-1
prefix is the shortest one for it and the best total length only shrinks.

The heuristics are **combined pruning tables**, built at run time by
breadth-first search over pairs of coordinates, which capture how the
coordinates interact and prune far harder than single-coordinate tables:

- `dist1 = max(sliceFlip, sliceTwist)` over (flip, slicePos) and
  (twist, slicePos)
- `dist2 = max(cpSp, epSp)` over (cp, sp) and (ep, sp)

Every move table and pruning table is built at run time, so the repository
ships no lookup tables at all.

**Determinism.** The search is bounded by counting nodes (35,000,000 per
cube), never by the clock. There is no `Date`, no `Math.random`, no time or
environment read used as a source of variation, so two executions write
byte-identical outputs.

## Usage

```sh
node main.ts
```

- Input: `$MAKEFUN_INPUT_DIR/<id>/cube.txt` (default `/input`) — 54
  facelet letters in Kociemba order (faces U, R, F, D, L, B).
- Output: `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`) —
  moves separated by spaces, half-turn metric, at most 1024 bytes.

Only `node:fs` and `node:path` are used. No dependencies, no install, no
network, no child processes.

## Practice results

On the kit's practice set (10 cubes), scored with the kit's scorer:

| instance | par | moves | points |
|----------|-----|-------|--------|
| i001     | 14  | 16    | 812.5  |
| i002     | 15  | 20    | 650.0  |
| i003     | 14  | 19    | 634.3  |
| i004     | 14  | 21    | 555.6  |
| i005     | 16  | 19    | 767.3  |
| i006     | 14  | 20    | 592.0  |
| i007     | 14  | 20    | 592.0  |
| i008     | 15  | 19    | 698.6  |
| i009     | 16  | 20    | 712.0  |
| i010     | 15  | 20    | 650.0  |

**Total score: 666,433 / 1,000,000** (house baseline two-phase 1.0.0:
564,967). Whole-set run takes about 19 seconds on this machine, inside
the 60-second wall budget. Two consecutive runs produce byte-identical
outputs.

## License

MIT — see `LICENSE`.
