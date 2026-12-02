// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// Exact DP line solving (forward/backward state machine over block placements)
// + constraint propagation to a fixed point + single-cell probing (try a cell
// both ways; a contradiction fixes the cell) + deterministic DFS backtracking
// guided by probe lookahead. Deterministic: no clock, no randomness; search is
// bounded by work-based node/probe budgets (never time-based), so two runs
// write identical bytes. Any grid satisfying every clue counts, so the first
// solution found is kept.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Per-line precomputed state machine. States: (j, r) = j blocks completed,
// r = 0 in a gap, r = 1..b[j] inside block j. Depends only on the clue, so it
// is built once per puzzle and reused by every line solve and probe.
interface LineInfo {
  n: number;
  k: number;
  S: number;
  off: Int32Array;
  nextF: Int32Array;
  nextE: Int32Array;
  acceptLast: number; // state id for "last block ends at the final cell", -1 if none
}

export function makeLineInfo(clue: Clue, n: number): LineInfo {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  let s = 0;
  for (let j = 0; j <= k; j++) {
    off[j] = s;
    s += 1 + (j < k ? clue[j] : 0);
  }
  const S = s;
  const nextF = new Int32Array(S).fill(-1);
  const nextE = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    const base = off[j];
    nextE[base] = base; // gap stays a gap on an empty cell
    if (j < k) {
      nextF[base] = base + 1; // start block j
      const b = clue[j];
      for (let r = 1; r < b; r++) nextF[base + r] = base + r + 1;
      nextE[base + b] = off[j + 1]; // block j completes, move to next gap
    }
  }
  return { n, k, S, off, nextF, nextE, acceptLast: k > 0 ? off[k - 1] + clue[k - 1] : -1 };
}

// Shared scratch buffers for solveLine (single-threaded, sequential calls).
let fwdBuf = new Uint8Array(0);
let bwdNext = new Uint8Array(0);
let bwdCur = new Uint8Array(0);
function ensureScratch(n: number, S: number): void {
  if (fwdBuf.length < (n + 1) * S) fwdBuf = new Uint8Array((n + 1) * S);
  if (bwdNext.length < S) {
    bwdNext = new Uint8Array(S);
    bwdCur = new Uint8Array(S);
  }
}

// Exact line solve: for every cell, decide whether it is forced filled, forced
// empty, or free, over ALL placements consistent with `known`. Writes forced
// values into `out` (UNKNOWN where free). Returns false on contradiction.
export function solveLine(info: LineInfo, known: Int8Array, out: Int8Array): boolean {
  const n = info.n;
  const S = info.S;
  const nextF = info.nextF;
  const nextE = info.nextE;
  ensureScratch(n, S);
  const fwd = fwdBuf;
  fwd.fill(0, 0, (n + 1) * S);
  fwd[info.off[0]] = 1;
  for (let i = 0; i < n; i++) {
    const row = i * S;
    const nx = (i + 1) * S;
    const kv = known[i];
    for (let st = 0; st < S; st++) {
      if (!fwd[row + st]) continue;
      if (kv !== EMPTY) {
        const t = nextF[st];
        if (t >= 0) fwd[nx + t] = 1;
      }
      if (kv !== FILLED) {
        const t = nextE[st];
        if (t >= 0) fwd[nx + t] = 1;
      }
    }
  }
  // Accepting states on the last row: all blocks placed, or last block ends here.
  const last = n * S;
  if (!fwd[last + info.off[info.k]] && (info.acceptLast < 0 || !fwd[last + info.acceptLast])) return false;
  // Backward pass; forced cell i uses fwd row i and backward row i+1 (bwdNext).
  bwdNext.fill(0);
  bwdNext[info.off[info.k]] = 1;
  if (info.acceptLast >= 0) bwdNext[info.acceptLast] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const frow = i * S;
    const kv = known[i];
    let canF = false;
    let canE = false;
    for (let st = 0; st < S; st++) {
      if (!fwd[frow + st]) continue;
      if (kv !== EMPTY) {
        const t = nextF[st];
        if (t >= 0 && bwdNext[t]) canF = true;
      }
      if (kv !== FILLED) {
        const t = nextE[st];
        if (t >= 0 && bwdNext[t]) canE = true;
      }
    }
    if (!canF && !canE) return false;
    out[i] = canF && !canE ? FILLED : !canF && canE ? EMPTY : UNKNOWN;
    // bwdCur = predecessors of bwdNext through cell i.
    bwdCur.fill(0);
    for (let st = 0; st < S; st++) {
      if (kv !== EMPTY) {
        const t = nextF[st];
        if (t >= 0 && bwdNext[t]) bwdCur[st] = 1;
      }
      if (kv !== FILLED) {
        const t = nextE[st];
        if (t >= 0 && bwdNext[t]) bwdCur[st] = 1;
      }
    }
    const tmp = bwdNext;
    bwdNext = bwdCur;
    bwdCur = tmp;
  }
  return true;
}

interface PuzzleInfo {
  p: Puzzle;
  rowInfo: LineInfo[];
  colInfo: LineInfo[];
}

export function makePuzzleInfo(p: Puzzle): PuzzleInfo {
  return {
    p,
    rowInfo: p.rows.map((c) => makeLineInfo(c, p.width)),
    colInfo: p.cols.map((c) => makeLineInfo(c, p.height)),
  };
}

interface PropResult {
  status: 'solved' | 'stuck' | 'contradiction';
  unknown: number;
}

// Propagate line solving over rows and columns until a fixed point.
// Mutates grid. Returns the outcome and the remaining unknown count.
export function propagate(info: PuzzleInfo, grid: Int8Array): PropResult {
  const p = info.p;
  const w = p.width;
  const h = p.height;
  const totalLines = h + w;
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown === 0) return { status: 'solved', unknown: 0 };
  const queue: number[] = [];
  const inQueue = new Uint8Array(totalLines);
  for (let i = 0; i < totalLines; i++) {
    queue.push(i);
    inQueue[i] = 1;
  }
  const line = new Int8Array(Math.max(w, h));
  const forced = new Int8Array(Math.max(w, h));
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQueue[li] = 0;
    const isRow = li < h;
    const liInfo = isRow ? info.rowInfo[li] : info.colInfo[li - h];
    const len = isRow ? w : h;
    for (let i = 0; i < len; i++) line[i] = isRow ? grid[li * w + i] : grid[i * w + (li - h)];
    if (!solveLine(liInfo, line.subarray(0, len), forced)) {
      return { status: 'contradiction', unknown };
    }
    for (let i = 0; i < len; i++) {
      const v = forced[i];
      if (v === UNKNOWN) continue;
      const idx = isRow ? li * w + i : i * w + (li - h);
      const cur = grid[idx];
      if (cur === UNKNOWN) {
        grid[idx] = v;
        unknown--;
        const cross = isRow ? h + i : i;
        if (!inQueue[cross]) {
          queue.push(cross);
          inQueue[cross] = 1;
        }
      } else if (cur !== v) {
        return { status: 'contradiction', unknown };
      }
    }
  }
  return { status: unknown === 0 ? 'solved' : 'stuck', unknown };
}

interface SearchState {
  nodes: number;
  probes: number;
  nodeBudget: number;
  probeBudget: number; // max propagate calls spent probing, per puzzle
  exhausted: boolean;
}

// Most constrained line: the row or column with the fewest unknown cells (> 0).
// Returns { isRow, index, cells: grid indexes of its unknown cells }.
export function mostConstrainedLine(info: PuzzleInfo, grid: Int8Array): { isRow: boolean; index: number; cells: number[] } {
  const p = info.p;
  const w = p.width;
  const h = p.height;
  let bestIsRow = true;
  let bestIndex = 0;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let c = 0;
    for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) c++;
    if (c > 0 && c < bestCount) {
      bestCount = c;
      bestIndex = y;
      bestIsRow = true;
      if (c === 1) break;
    }
  }
  if (bestCount !== 1) {
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestIndex = x;
        bestIsRow = false;
        if (c === 1) break;
      }
    }
  }
  const cells: number[] = [];
  if (bestIsRow) {
    for (let x = 0; x < w; x++) if (grid[bestIndex * w + x] === UNKNOWN) cells.push(bestIndex * w + x);
  } else {
    for (let y = 0; y < h; y++) if (grid[y * w + bestIndex] === UNKNOWN) cells.push(y * w + bestIndex);
  }
  return { isRow: bestIsRow, index: bestIndex, cells };
}

interface ProbeResult {
  status: 'solved' | 'stuck' | 'contradiction';
  unknown: number;
  branchCell: number;
  branchValue: number;
}

// Probe the most constrained line's unknown cells: try each both ways with
// propagation; a contradiction fixes the cell to the other value. Repeat until
// no probe fixes anything. Returns lookahead info for branching when stuck.
export function probe(info: PuzzleInfo, grid: Int8Array, st: SearchState): ProbeResult {
  let bestCell = -1;
  let bestValue = FILLED;
  let bestScore = Infinity;
  let bestSum = Infinity;
  for (let round = 0; round < 64; round++) {
    const r = propagate(info, grid);
    if (r.status !== 'stuck') return { status: r.status, unknown: r.unknown, branchCell: -1, branchValue: FILLED };
    if (st.probes > st.probeBudget) {
      return { status: 'stuck', unknown: r.unknown, branchCell: bestCell, branchValue: bestValue };
    }
    const line = mostConstrainedLine(info, grid);
    const cells = line.cells;
    // Cap the cells probed per round (deterministic: first N of the line).
    const probeCells = cells.length > 24 ? cells.slice(0, 24) : cells;
    let fixed = false;
    bestCell = -1;
    bestScore = Infinity;
    bestSum = Infinity;
    for (const cell of probeCells) {
      let unkF = -1;
      let unkE = -1;
      // Try FILLED.
      {
        const trial = grid.slice();
        trial[cell] = FILLED;
        const tr = propagate(info, trial);
        st.probes++;
        if (tr.status === 'contradiction') {
          grid[cell] = EMPTY;
          fixed = true;
          break;
        }
        if (tr.status === 'solved') {
          grid.set(trial);
          return { status: 'solved', unknown: 0, branchCell: -1, branchValue: FILLED };
        }
        unkF = tr.unknown;
      }
      // Try EMPTY.
      {
        const trial = grid.slice();
        trial[cell] = EMPTY;
        const tr = propagate(info, trial);
        st.probes++;
        if (tr.status === 'contradiction') {
          grid[cell] = FILLED;
          fixed = true;
          break;
        }
        if (tr.status === 'solved') {
          grid.set(trial);
          return { status: 'solved', unknown: 0, branchCell: -1, branchValue: FILLED };
        }
        unkE = tr.unknown;
      }
      // Lookahead score: prefer the cell whose worse side stays smallest.
      const score = Math.max(unkF, unkE);
      const sum = unkF + unkE;
      if (score < bestScore || (score === bestScore && sum < bestSum)) {
        bestScore = score;
        bestSum = sum;
        bestCell = cell;
        bestValue = unkF <= unkE ? FILLED : EMPTY;
      }
      if (st.probes > st.probeBudget) break;
    }
    if (!fixed) {
      return { status: 'stuck', unknown: r.unknown, branchCell: bestCell, branchValue: bestValue };
    }
  }
  const r = propagate(info, grid);
  return { status: r.status, unknown: r.unknown, branchCell: bestCell, branchValue: bestValue };
}

interface Frame {
  grid: Int8Array;
  cell: number;
  firstValue: number;
  stage: number; // 0 = try firstValue next, 1 = try other next, 2 = done
}

// Depth-first search with propagation + probing at every node, implemented with
// an explicit stack (search depth can reach thousands of levels on 70x70 grids,
// far past the JS call stack). Returns a solved grid or null.
export function dfs(info: PuzzleInfo, root: Int8Array, st: SearchState): Int8Array | null {
  const stack: Frame[] = [{ grid: root, cell: -1, firstValue: FILLED, stage: 0 }];
  while (stack.length > 0) {
    if (st.exhausted) return null;
    const frame = stack[stack.length - 1];
    if (frame.cell === -1) {
      st.nodes++;
      if (st.nodes > st.nodeBudget) {
        st.exhausted = true;
        return null;
      }
      const pr = probe(info, frame.grid, st);
      if (pr.status === 'contradiction') {
        stack.pop();
        continue;
      }
      if (pr.status === 'solved') return frame.grid;
      if (pr.branchCell === -1) {
        // Probing found nothing to branch on (probe budget spent): fall back to
        // the most constrained line's first unknown cell.
        const line = mostConstrainedLine(info, frame.grid);
        if (line.cells.length === 0) {
          stack.pop();
          continue;
        }
        frame.cell = line.cells[0];
        frame.firstValue = FILLED;
      } else {
        frame.cell = pr.branchCell;
        frame.firstValue = pr.branchValue;
      }
    }
    if (frame.stage === 0) {
      frame.stage = 1;
      const next = frame.grid.slice();
      next[frame.cell] = frame.firstValue;
      stack.push({ grid: next, cell: -1, firstValue: FILLED, stage: 0 });
    } else if (frame.stage === 1) {
      frame.stage = 2;
      const next = frame.grid.slice();
      next[frame.cell] = frame.firstValue === FILLED ? EMPTY : FILLED;
      stack.push({ grid: next, cell: -1, firstValue: FILLED, stage: 0 });
    } else {
      stack.pop();
    }
  }
  return null;
}

export function solvePuzzle(p: Puzzle, nodeBudget: number, probeBudget: number): { grid: Int8Array; solved: boolean; nodes: number; probes: number } {
  const info = makePuzzleInfo(p);
  const grid = new Int8Array(p.width * p.height);
  const st: SearchState = { nodes: 0, probes: 0, nodeBudget, probeBudget, exhausted: false };
  const solved = dfs(info, grid, st);
  if (solved !== null) return { grid: solved, solved: true, nodes: st.nodes, probes: st.probes };
  return { grid, solved: false, nodes: st.nodes, probes: st.probes };
}

export function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) {
  for (const id of readdirSync(I).sort()) {
    const t0 = Date.now();
    const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    // Work-based budgets per puzzle; total work stays far inside the 60 s wall.
    // Small puzzles solve in a handful of nodes; the large ones are far past
    // what propagation + probing can crack, so they get a token budget only
    // (a full attempt there would burn the whole wall for ~0 chance).
    const area = puzzle.width * puzzle.height;
    const small = area <= 1600;
    const { grid, solved, nodes, probes } = solvePuzzle(
      puzzle,
      small ? 200000 : 100,
      small ? 200000 : 100,
    );
    if (DEBUG) console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} probes=${probes} ms=${Date.now() - t0}`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}
