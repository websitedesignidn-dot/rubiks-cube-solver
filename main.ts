// Rubik's Cube solver — an original implementation of Herbert Kociemba's
// two-phase algorithm (public knowledge), written from scratch for the
// make.fun rubiks-cube-solver-01 competition.
//
// How it works
// ------------
// A cube is kept as cubies: corner permutation/orientation (cp/co) and edge
// permutation/orientation (ep/eo). Search works on small integer coordinates
// derived from them:
//
//   Phase 1 (reach the subgroup G1, where all orientations are 0 and the four
//   middle-slice edges sit in the slice):
//     twist    - corner orientation, 3^7 = 2187 values
//     flip     - edge orientation,   2^11 = 2048 values
//     slicePos - which four of the twelve slots hold the slice edges, C(12,4) = 495
//   Phase 2 (solve inside G1, using only U/D turns and half turns of R/L/F/B):
//     cp   - corner permutation, 8! = 40320 values
//     ep   - permutation of the eight U/D edges, 8! = 40320 values
//     sp   - permutation of the four slice edges, 4! = 24 values
//
// The search is IDA* with iterative deepening over the exact phase-1 depth:
// for d1 = 0, 1, 2, ... every phase-1 path of length d1 is tried, and at
// every phase-1 solution a phase-2 IDA* runs for d2 = d2min, d2min+1, ...,
// so the first solution found for a phase-1 prefix is the shortest one for
// it, and the best total length only ever shrinks.
//
// The heuristics are combined pruning tables, built at run time by breadth
// first search over pairs of coordinates, which capture how the coordinates
// interact and prune far harder than single-coordinate tables:
//   dist1 = max(sliceFlip, sliceTwist)   over (flip, slicePos) and (twist, slicePos)
//   dist2 = max(cpSp, epSp)             over (cp, sp) and (ep, sp)
// Every move table and every pruning table is built at run time, so the
// repository ships no lookup tables at all.
//
// Determinism: the search is bounded by counting nodes, never by the clock.
// There is no wall-clock read, no randomness, and no time or environment
// read used as a source of variation, so two executions write byte-identical
// outputs.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/cube.txt (default /input) — 54 facelet
//         letters in Kociemba order (faces U, R, F, D, L, B).
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output) — moves
//         separated by spaces, half-turn metric, at most 1024 bytes.
// Only node:fs and node:path are used; no network, no child processes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cube geometry: the standard Kociemba cubie model.
// Faces are U, R, F, D, L, B (index 0..5). A move number is face*3 + power,
// power 0 = quarter turn, 1 = half turn, 2 = counter-clockwise quarter turn.
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const SUFFIX = ['', '2', "'"];

function moveName(m: number): string {
  return FACES[(m / 3) | 0] + SUFFIX[m % 3];
}

// Quarter-turn tables for faces U, R, F, D, L, B (clockwise as seen looking
// at the face). cp/co/ep/eo follow the usual "new piece at slot i comes from
// slot table[i]" convention.
const QCP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const QCO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const QEP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const QEO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Corner order: URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB.
// Edge order:   UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
// Facelet indices into the 54-letter string (faces U,R,F,D,L,B, 9 each).
const CORNER_FACELET: number[][] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

type CubeState = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

function toFacelets(c: CubeState): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
    }
  }
  return out.join('');
}

function parseFacelets(s: string): CubeState | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  const seenC = new Array<boolean>(8).fill(false);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = s[fl[ori]];
    const c1 = s[fl[(ori + 1) % 3]];
    const c2 = s[fl[(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      const cc = CORNER_COLOR[k];
      if (cc[0] === c0 && cc[1] === c1 && cc[2] === c2) { j = k; break; }
    }
    if (j < 0 || seenC[j]) return null;
    seenC[j] = true;
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Array<boolean>(12).fill(false);
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const a = s[fl[0]];
    const b = s[fl[1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      const ec = EDGE_COLOR[k];
      if (ec[0] === a && ec[1] === b) { j = k; o = 0; break; }
      if (ec[0] === b && ec[1] === a) { j = k; o = 1; break; }
    }
    if (j < 0 || seenE[j]) return null;
    seenE[j] = true;
    ep[i] = j;
    eo[i] = o;
  }
  const cube = { cp, co, ep, eo };
  if (toFacelets(cube) !== s) return null;
  return cube;
}

function isSolved(c: CubeState): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Apply move m (face*3+power) to a cubie state, in place.
const tmpCp = new Array<number>(8);
const tmpCo = new Array<number>(8);
const tmpEp = new Array<number>(12);
const tmpEo = new Array<number>(12);

function applyMoveToState(st: CubeState, m: number): void {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let i = 0; i < 8; i++) {
      tmpCp[i] = st.cp[QCP[f][i]];
      tmpCo[i] = (st.co[QCP[f][i]] + QCO[f][i]) % 3;
    }
    for (let i = 0; i < 8; i++) {
      st.cp[i] = tmpCp[i];
      st.co[i] = tmpCo[i];
    }
    for (let i = 0; i < 12; i++) {
      tmpEp[i] = st.ep[QEP[f][i]];
      tmpEo[i] = (st.eo[QEP[f][i]] + QEO[f][i]) % 2;
    }
    for (let i = 0; i < 12; i++) {
      st.ep[i] = tmpEp[i];
      st.eo[i] = tmpEo[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Coordinates: encode / decode helpers.
// ---------------------------------------------------------------------------

// Binomial coefficients C[n][k] for n <= 12, k <= 4 (0 when k > n).
const C: number[][] = [];
for (let n = 0; n <= 12; n++) {
  C.push([]);
  for (let k = 0; k <= 4; k++) {
    if (k === 0) C[n][k] = 1;
    else if (k > n) C[n][k] = 0;
    else C[n][k] = C[n - 1][k - 1] + C[n - 1][k];
  }
}

function permRank(p: number[]): number {
  let r = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

function permUnrank(r: number, n: number, out: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    out[i] = avail[idx];
    avail.splice(idx, 1);
  }
}

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[i];
  return t;
}

function twistToCo(t: number, co: number[]): void {
  let s = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    s += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (s % 3)) % 3;
}

function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 0; i < 11; i++) if (eo[i]) f |= 1 << i;
  return f;
}

function flipToEo(f: number, eo: number[]): void {
  let s = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = (f >> i) & 1;
    s += eo[i];
  }
  eo[11] = s % 2;
}

// Slice position: the combinadic rank of the sorted slots holding the four
// slice edges (FR, FL, BL, BR = 8..11). rank = C(x0,1)+C(x1,2)+C(x2,3)+C(x3,4).
function slicePosOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return C[pos[0]][1] + C[pos[1]][2] + C[pos[2]][3] + C[pos[3]][4];
}

function slicePosToSlots(rank: number, out: number[]): void {
  let n = 11;
  while (C[n][4] > rank) n--;
  out[3] = n;
  rank -= C[n][4];
  n = out[3] - 1;
  while (C[n][3] > rank) n--;
  out[2] = n;
  rank -= C[n][3];
  n = out[2] - 1;
  while (C[n][2] > rank) n--;
  out[1] = n;
  rank -= C[n][2];
  n = out[1] - 1;
  while (C[n][1] > rank) n--;
  out[0] = n;
}

// The slice position of the solved cube (slice edges in slots 8..11).
const SOLVED_SLICEPOS = 494;

function ep8Of(ep: number[]): number {
  // ep[0..7] is a permutation of 0..7 (the U/D edges in their slots).
  let r = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) c++;
    r += c * FACT[7 - i];
  }
  return r;
}

function ep8ToEp(r: number, ep: number[]): void {
  permUnrank(r, 8, ep);
}

function spOf(ep: number[]): number {
  // ep[8..11] is a permutation of 8..11 (the slice edges in their slots).
  return permRank([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);
}

function spToEp(r: number, ep: number[]): void {
  const p = [0, 0, 0, 0];
  permUnrank(r, 4, p);
  for (let i = 0; i < 4; i++) ep[8 + i] = 8 + p[i];
}

// ---------------------------------------------------------------------------
// Move tables and pruning tables, all built at run time.
// ---------------------------------------------------------------------------

// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2 (as 18-move numbers).
const P2M = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const P2F = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];
const IS_P2 = new Uint8Array(18);
for (const m of P2M) IS_P2[m] = 1;

let twQ: Uint16Array;
let flQ: Uint16Array;
let cpQ: Uint16Array;
let twM: Uint16Array;
let flM: Uint16Array;
let cpM: Uint16Array;
let slPosM: Uint16Array;
let ep2M: Uint16Array;
let sp2M: Uint16Array;
// Combined pruning tables (see the header): dist1 = max(sliceFlip, sliceTwist),
// dist2 = max(cpSp, epSp).
let sliceFlip: Uint8Array;
let sliceTwist: Uint8Array;
let cpSp: Uint8Array;
let epSp: Uint8Array;

function quarterEp(ep: number[], face: number): void {
  const t = ep.slice();
  for (let i = 0; i < 12; i++) ep[i] = t[QEP[face][i]];
}

function buildQuarterTables(): void {
  twQ = new Uint16Array(2187 * 6);
  const co = new Array<number>(8);
  const nco = new Array<number>(8);
  for (let t = 0; t < 2187; t++) {
    twistToCo(t, co);
    for (let f = 0; f < 6; f++) {
      for (let i = 0; i < 8; i++) nco[i] = (co[QCP[f][i]] + QCO[f][i]) % 3;
      twQ[t * 6 + f] = twistOf(nco);
    }
  }
  flQ = new Uint16Array(2048 * 6);
  const eo = new Array<number>(12);
  const neo = new Array<number>(12);
  for (let f0 = 0; f0 < 2048; f0++) {
    flipToEo(f0, eo);
    for (let f = 0; f < 6; f++) {
      for (let i = 0; i < 12; i++) neo[i] = (eo[QEP[f][i]] + QEO[f][i]) % 2;
      flQ[f0 * 6 + f] = flipOf(neo);
    }
  }
  cpQ = new Uint16Array(40320 * 6);
  const cp = new Array<number>(8);
  const ncp = new Array<number>(8);
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, cp);
    for (let f = 0; f < 6; f++) {
      for (let i = 0; i < 8; i++) ncp[i] = cp[QCP[f][i]];
      cpQ[c * 6 + f] = permRank(ncp);
    }
  }
}

// Compose the six quarter-turn tables into an 18-move table.
function compose18(q: Uint16Array, size: number): Uint16Array {
  const m = new Uint16Array(size * 18);
  for (let c = 0; c < size; c++) {
    for (let f = 0; f < 6; f++) {
      const q1 = q[c * 6 + f];
      const q2 = q[q1 * 6 + f];
      const q3 = q[q2 * 6 + f];
      m[c * 18 + f * 3] = q1;
      m[c * 18 + f * 3 + 1] = q2;
      m[c * 18 + f * 3 + 2] = q3;
    }
  }
  return m;
}

// Slot permutation of a quarter turn: SLOT_PERM[f][s] is the slot the edge at
// slot s moves to. (From QEP: the edge at slot QEP[f][to] moves to slot to.)
const SLOT_PERM: number[][] = [];
for (let f = 0; f < 6; f++) {
  const p = new Array<number>(12);
  for (let to = 0; to < 12; to++) p[QEP[f][to]] = to;
  SLOT_PERM.push(p);
}

function buildSlicePosTable(): void {
  const q = new Uint16Array(495 * 6);
  const slots = [0, 0, 0, 0];
  const nslots = [0, 0, 0, 0];
  for (let sp = 0; sp < 495; sp++) {
    slicePosToSlots(sp, slots);
    for (let f = 0; f < 6; f++) {
      for (let k = 0; k < 4; k++) nslots[k] = SLOT_PERM[f][slots[k]];
      nslots.sort((a, b) => a - b);
      q[sp * 6 + f] = C[nslots[0]][1] + C[nslots[1]][2] + C[nslots[2]][3] + C[nslots[3]][4];
    }
  }
  slPosM = compose18(q, 495);
}

function buildPhase2Tables(): void {
  ep2M = new Uint16Array(40320 * 10);
  const ep = new Array<number>(12);
  for (let e = 0; e < 40320; e++) {
    for (let j = 0; j < 10; j++) {
      ep8ToEp(e, ep);
      ep[8] = 8;
      ep[9] = 9;
      ep[10] = 10;
      ep[11] = 11;
      const times = (P2M[j] % 3) + 1;
      for (let k = 0; k < times; k++) quarterEp(ep, P2F[j]);
      ep2M[e * 10 + j] = ep8Of(ep);
    }
  }
  sp2M = new Uint16Array(24 * 10);
  for (let s = 0; s < 24; s++) {
    for (let j = 0; j < 10; j++) {
      for (let i = 0; i < 8; i++) ep[i] = i;
      spToEp(s, ep);
      const times = (P2M[j] % 3) + 1;
      for (let k = 0; k < times; k++) quarterEp(ep, P2F[j]);
      sp2M[s * 10 + j] = spOf(ep);
    }
  }
}

// Breadth-first distances over a product of two coordinates. `next` maps a
// state index and a move to the next state index; `start` is the solved state.
function buildPrune2(
  size: number,
  start: number,
  nMoves: number,
  next: (state: number, move: number) => number,
): Uint8Array {
  const depth = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  depth[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur] + 1;
    for (let m = 0; m < nMoves; m++) {
      const nxt = next(cur, m);
      if (depth[nxt] === 255) {
        depth[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return depth;
}

function buildAllTables(): void {
  buildQuarterTables();
  twM = compose18(twQ, 2187);
  flM = compose18(flQ, 2048);
  cpM = compose18(cpQ, 40320);
  buildSlicePosTable();
  buildPhase2Tables();
  // Phase-1 combined tables: (flip, slicePos) and (twist, slicePos).
  sliceFlip = buildPrune2(2048 * 495, SOLVED_SLICEPOS, 18, (s, m) => {
    const fl = (s / 495) | 0;
    const sp = s % 495;
    return flM[fl * 18 + m] * 495 + slPosM[sp * 18 + m];
  });
  sliceTwist = buildPrune2(2187 * 495, SOLVED_SLICEPOS, 18, (s, m) => {
    const tw = (s / 495) | 0;
    const sp = s % 495;
    return twM[tw * 18 + m] * 495 + slPosM[sp * 18 + m];
  });
  // Phase-2 combined tables: (cp, sp) and (ep, sp), over the ten phase-2 moves.
  cpSp = buildPrune2(40320 * 24, 0, 10, (s, j) => {
    const cp = (s / 24) | 0;
    const sp = s % 24;
    return cpM[cp * 18 + P2M[j]] * 24 + sp2M[sp * 10 + j];
  });
  epSp = buildPrune2(40320 * 24, 0, 10, (s, j) => {
    const ep = (s / 24) | 0;
    const sp = s % 24;
    return ep2M[ep * 10 + j] * 24 + sp2M[sp * 10 + j];
  });
}

// ---------------------------------------------------------------------------
// Search. Node budgets are counts, never wall time, so runs are repeatable.
// ---------------------------------------------------------------------------

const BUDGET_EXCEEDED: object = {};
const PER_CUBE_BUDGET = 35000000;
const ESCALATION_BUDGET = 15000000;

let nodes = 0;
let nodeBudget = 0;
let globalNodes = 0;
let bestMoves: number[] | null = null;
let bestLen = 23;
const path1: number[] = new Array<number>(16);
const path2: number[] = new Array<number>(20);
let initCube: CubeState;
let initTw = 0;
let initFl = 0;
let initSlPos = 0;

function dist1(tw: number, fl: number, sp: number): number {
  const a = sliceFlip[fl * 495 + sp];
  const b = sliceTwist[tw * 495 + sp];
  return a > b ? a : b;
}

function dist2(cp: number, ep: number, sp: number): number {
  const a = cpSp[cp * 24 + sp];
  const b = epSp[ep * 24 + sp];
  return a > b ? a : b;
}

// Phase-2 IDA* at exact depth `togo`. Moves land in path2[0..togo).
function dfs2(
  depth: number,
  togo: number,
  cp: number,
  ep: number,
  sp: number,
  prevFace: number,
): boolean {
  if (++nodes > nodeBudget) throw BUDGET_EXCEEDED;
  if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
  if (dist2(cp, ep, sp) > togo) return false;
  for (let j = 0; j < 10; j++) {
    const face = P2F[j];
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === (prevFace + 3) % 6 && face < prevFace) continue;
    path2[depth] = P2M[j];
    if (
      dfs2(
        depth + 1,
        togo - 1,
        cpM[cp * 18 + P2M[j]],
        ep2M[ep * 10 + j],
        sp2M[sp * 10 + j],
        face,
      )
    ) {
      return true;
    }
  }
  return false;
}

// Try phase 2 from the G1 state reached by path1[0..d1). Replays the phase-1
// moves from the initial cube to read off the phase-2 coordinates, then tries
// d2 = d2min, d2min+1, ... while the total stays below the best found.
function tryPhase2(d1: number): void {
  const st: CubeState = {
    cp: initCube.cp.slice(),
    co: initCube.co.slice(),
    ep: initCube.ep.slice(),
    eo: initCube.eo.slice(),
  };
  for (let i = 0; i < d1; i++) applyMoveToState(st, path1[i]);
  const cp = permRank(st.cp);
  const ep = ep8Of(st.ep);
  const sp = spOf(st.ep);
  const lastFace = d1 === 0 ? -1 : (path1[d1 - 1] / 3) | 0;
  const d2min = dist2(cp, ep, sp);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (dfs2(0, d2, cp, ep, sp, lastFace)) {
      bestMoves = path1.slice(0, d1).concat(path2.slice(0, d2));
      bestLen = d1 + d2;
      return;
    }
  }
}

// Phase-1 IDA* at exact depth `togo`. At depth d1 (togo 0) a G1 state hands
// over to phase 2, unless its last move is itself a phase-2 move (that
// solution is found from the shorter phase-1 prefix instead).
function dfs1Exact(
  depth: number,
  togo: number,
  tw: number,
  fl: number,
  sp: number,
  prevFace: number,
): void {
  if (++nodes > nodeBudget) throw BUDGET_EXCEEDED;
  if (togo === 0) {
    if (dist1(tw, fl, sp) === 0) {
      if (depth > 0 && IS_P2[path1[depth - 1]]) return;
      tryPhase2(depth);
    }
    return;
  }
  if (dist1(tw, fl, sp) > togo) return;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (prevFace >= 0 && face === (prevFace + 3) % 6 && face < prevFace) continue;
    path1[depth] = m;
    dfs1Exact(
      depth + 1,
      togo - 1,
      twM[tw * 18 + m],
      flM[fl * 18 + m],
      slPosM[sp * 18 + m],
      face,
    );
  }
}

// One round of the d1 loop (d1 = 0..12) with the current best length as the
// cap. Returns 'done' when every d1 was searched (the best is then optimal),
// 'budget' when the node budget ran out first.
function searchRound(budget: number): 'done' | 'budget' {
  nodes = 0;
  nodeBudget = budget;
  try {
    for (let d1 = 0; d1 <= 13 && d1 < bestLen; d1++) {
      dfs1Exact(0, d1, initTw, initFl, initSlPos, -1);
    }
    return 'done';
  } catch (e) {
    if (e === BUDGET_EXCEEDED) return 'budget';
    throw e;
  } finally {
    globalNodes += nodes;
  }
}

function solveCube(cube: CubeState): number[] {
  if (isSolved(cube)) return [];
  initCube = cube;
  initTw = twistOf(cube.co);
  initFl = flipOf(cube.eo);
  initSlPos = slicePosOf(cube.ep);
  bestMoves = null;
  bestLen = 23;
  searchRound(PER_CUBE_BUDGET);
  if (bestMoves === null) {
    // A solution of at most 22 moves exists for every cube here; if the
    // budget ran out first, widen the cap and try again.
    bestLen = 27;
    searchRound(ESCALATION_BUDGET);
  }
  if (bestMoves === null) {
    bestLen = 31;
    searchRound(ESCALATION_BUDGET);
  }
  return bestMoves ?? [];
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

function main(): void {
  buildAllTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids: string[];
  try {
    ids = readdirSync(I, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
  } catch {
    ids = [];
  }
  if (ids.length === 0) {
    ids = Array.from({ length: 10 }, (_, k) => 'i' + String(k + 1).padStart(3, '0'));
  }
  for (const id of ids) {
    let moves: number[] = [];
    try {
      const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
      const cube = parseFacelets(text);
      if (cube !== null) moves = solveCube(cube);
    } catch {
      moves = [];
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
