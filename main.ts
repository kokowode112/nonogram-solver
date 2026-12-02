// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers 10 puzzles in one run (60 s wall for the whole set).
// Strategy: exact DP line solving to a fixed point, then depth-first search
// branching on the most constrained line — whole-line placements when the
// line has few of them, otherwise a single cell — with propagation after
// every decision. Work is budgeted by counting line solves, never by the
// clock, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// A line with more consistent placements than this is branched on by cell,
// not by enumerating its placements.
const PLACE_LIMIT = 32;
// Line solves allowed per puzzle, by size. Deterministic: the count, not
// the clock, decides when a puzzle's search stops. Small puzzles solve in
// under a thousand; the 40-50 tier gets room for a real search; the 60-70
// tier fails fast — line probing barely moves those, so a big budget there
// only burns the shared 60 s wall.
function workBudgetFor(p: Puzzle): number {
  const area = p.width * p.height;
  if (area < 800) return 5000;
  if (area < 2500) return 200000;
  return 20000;
}
// Line solves a single node's full probe may spend (on top of the work
// already spent); the probe stops starting new cells past it.
const NODE_PROBE_ALLOWANCE = 60000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/**
 * One puzzle's solver. Scratch buffers are allocated once and reused, so the
 * hot line-solve loop allocates nothing.
 */
export class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  work = 0;
  budget: number;
  aborted = false;
  // Scratch, sized for the longest line / most blocks of this puzzle.
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Int32Array;
  prefE: Int32Array;
  prefF: Int32Array;
  canEmpty: Uint8Array;
  diff: Int32Array;
  line: Int8Array;
  out: Int8Array;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  // Cells propagate() changed, in order (each at most once per call).
  changed: Int32Array;
  changedLen = 0;
  // Reusable trial grids for probeCell (avoids an allocation per trial).
  trialA: Int8Array;
  trialB: Int8Array;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.W * this.H);
    this.budget = budget;
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const L = this.maxL;
    const K = this.maxK;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.cnt = new Int32Array((K + 1) * (L + 1));
    this.prefE = new Int32Array(L + 1);
    this.prefF = new Int32Array(L + 1);
    this.canEmpty = new Uint8Array(L);
    this.diff = new Int32Array(L + 1);
    this.line = new Int8Array(L);
    this.out = new Int8Array(L);
    this.rowBuf = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.changed = new Int32Array(this.W * this.H);
    this.trialA = new Int8Array(this.W * this.H);
    this.trialB = new Int8Array(this.W * this.H);
  }

  private tick(): boolean {
    if (++this.work > this.budget) {
      this.aborted = true;
      return false;
    }
    return true;
  }

  /** Prefix sums of EMPTY / FILLED over `line` (length L). */
  private prefix(line: Int8Array, L: number): void {
    this.prefE[0] = 0;
    this.prefF[0] = 0;
    for (let i = 0; i < L; i++) {
      this.prefE[i + 1] = this.prefE[i] + (line[i] === EMPTY ? 1 : 0);
      this.prefF[i + 1] = this.prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  private noEmpty(a: number, b: number): boolean {
    return this.prefE[b] - this.prefE[a] === 0;
  }
  private noFilled(a: number, b: number): boolean {
    return this.prefF[b] - this.prefF[a] === 0;
  }

  /**
   * Forward/backward feasibility tables for `line` against `clue`.
   * fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i). bwd[j*(L+2)+i]: blocks
   * j..k-1 fit in [i, L). Returns false when no placement fits at all.
   */
  private tables(line: Int8Array, clue: number[], L: number): boolean {
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    this.prefix(line, L);
    const fwd = this.fwd;
    const bwd = this.bwd;
    // The buffers are reused across lines: clear only the boundary cells
    // the DP never writes (fwd[j][0] for j >= 1, bwd[j][L] for j < k), so
    // no stale value leaks into the next line's tables.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && this.noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  /**
   * Exact line solve: writes into `out` the cells every consistent placement
   * agrees on (UNKNOWN where placements disagree). Returns false on
   * contradiction. `line` is read, never written.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    if (!this.tick()) return false;
    const L = line.length;
    const k = clue.length;
    if (!this.tables(line, clue, L)) return false;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // canEmpty[c]: some placement leaves c empty.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        this.canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      this.canEmpty[c] = e;
    }
    // diff marks cells filled by at least one feasible placement of a block.
    this.diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.diff[s]++;
        this.diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.diff[c];
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements of `line` against `clue`, capped at `cap`. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    if (!this.tick()) return cap + 1;
    const L = line.length;
    const k = clue.length;
    this.prefix(line, L);
    const W1 = L + 1;
    const cnt = this.cnt;
    for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
    for (let i = 0; i <= L; i++) cnt[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n > cap ? cap : n;
      }
    }
    return cnt[k * W1 + L];
  }

  /**
   * Every placement of `line` against `clue`, as full lines (no UNKNOWN
   * cells), in deterministic order: blocks left to right, earliest start
   * first. Collected up front: callers propagate each placement afterwards,
   * which reuses this solver's scratch, so enumeration must finish first.
   */
  enumPlacements(line: Int8Array, clue: number[]): Int8Array[] {
    const out: Int8Array[] = [];
    const L = line.length;
    const k = clue.length;
    if (!this.tables(line, clue, L)) return out;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const cur = new Int8Array(L);
    for (let i = 0; i < L; i++) cur[i] = line[i] === UNKNOWN ? EMPTY : line[i];
    const gen = (j: number, pos: number): void => {
      if (this.aborted) return;
      if (j === k) {
        if (pos >= L || this.noFilled(pos, L)) out.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        if (!this.noFilled(pos, s)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let c = s; c < e; c++) cur[c] = FILLED;
        gen(j + 1, e + 1);
        for (let c = s; c < e; c++) cur[c] = EMPTY;
        if (this.aborted) return;
      }
    };
    gen(0, 0);
    return out;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). Only dirty
   * lines are solved; solved lines mark the crossing lines dirty. Returns
   * 'solved' | 'stuck' | 'contradiction'.
   */
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): string {
    const W = this.W;
    const H = this.H;
    this.changedLen = 0;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(this.rowBuf, this.rows[y], this.out)) return 'contradiction';
        if (this.aborted) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.out[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.out[x];
            this.changed[this.changedLen++] = y * W + x;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(this.colBuf, this.cols[x], this.out)) return 'contradiction';
        if (this.aborted) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.out[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.out[y];
            this.changed[this.changedLen++] = y * W + x;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    // No unknown cell left: a full line was skipped above, so verify the
    // whole grid against every clue before calling it solved.
    return this.verifyGrid(grid) ? 'solved' : 'contradiction';
  }

  /** Whether a full grid satisfies every row and column clue. */
  private verifyGrid(grid: Int8Array): boolean {
    const W = this.W;
    const H = this.H;
    for (let y = 0; y < H; y++) if (!this.lineMatches(grid, y * W, 1, W, this.rows[y])) return false;
    for (let x = 0; x < W; x++) if (!this.lineMatches(grid, x, W, H, this.cols[x])) return false;
    return true;
  }

  private lineMatches(grid: Int8Array, start: number, step: number, len: number, clue: number[]): boolean {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (grid[start + i * step] === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi++] !== run) return false;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi++] !== run) return false;
    }
    return bi === clue.length;
  }

  /** The line (row or column) with the fewest unknown cells, if any. */
  pickLine(grid: Int8Array): { row: boolean; idx: number; unknown: number } | null {
    const W = this.W;
    const H = this.H;
    let best: { row: boolean; idx: number; unknown: number } | null = null;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (!best || n < best.unknown)) best = { row: true, idx: y, unknown: n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (!best || n < best.unknown)) best = { row: false, idx: x, unknown: n };
    }
    return best;
  }

  private allDirty(): { rowDirty: Uint8Array; colDirty: Uint8Array } {
    return { rowDirty: new Uint8Array(this.H).fill(1), colDirty: new Uint8Array(this.W).fill(1) };
  }

  /** Copy the grid, then apply one line's placement to it. */
  private childWithLine(grid: Int8Array, row: boolean, idx: number, placement: Int8Array): Int8Array {
    const g = grid.slice();
    if (row) {
      for (let x = 0; x < this.W; x++) g[idx * this.W + x] = placement[x];
    } else {
      for (let y = 0; y < this.H; y++) g[y * this.W + idx] = placement[y];
    }
    return g;
  }

  /**
   * Depth-first search from a grid at a fixed point (or one whose dirty
   * lines are given). Returns a solved grid, or null when this branch has
   * no solution (or the work budget ran out).
   */
  private dfs(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Int8Array | null {
    if (this.aborted) return null;
    let status = this.propagate(grid, rowDirty, colDirty);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    // Probe the whole grid at every node; when probing forces cells,
    // re-propagate and probe again instead of branching blind.
    for (;;) {
      const pr = this.probeGrid(grid, this.work + NODE_PROBE_ALLOWANCE);
      if (pr instanceof Int8Array) return pr;
      if (pr === 'dead') return null;
      if (pr === 'restart') {
        status = this.propagate(grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
        if (status === 'solved') return grid;
        if (status !== 'stuck') return null;
        continue;
      }
      const line = this.pickLine(grid);
      if (!line) return null;
    // Read the branching line's current cells.
    const L = line.row ? this.W : this.H;
    const buf = new Int8Array(L);
    if (line.row) {
      for (let x = 0; x < this.W; x++) buf[x] = grid[line.idx * this.W + x];
    } else {
      for (let y = 0; y < this.H; y++) buf[y] = grid[y * this.W + line.idx];
    }
    const clue = line.row ? this.rows[line.idx] : this.cols[line.idx];
    const count = this.countPlacements(buf, clue, PLACE_LIMIT + 1);
    if (this.aborted) return null;
    if (count <= PLACE_LIMIT) {
      // Branch on whole-line placements; intersect the survivors first.
      const survivors: Int8Array[] = [];
      let solved: Int8Array | null = null;
      for (const placement of this.enumPlacements(buf, clue)) {
        if (solved || this.aborted) break;
        const child = this.childWithLine(grid, line.row, line.idx, placement);
        // Only the lines crossing the placed line can move.
        const rd = new Uint8Array(this.H);
        const cd = new Uint8Array(this.W);
        if (line.row) cd.fill(1);
        else rd.fill(1);
        const st = this.propagate(child, rd, cd);
        if (st === 'solved') solved = child;
        else if (st === 'stuck') survivors.push(child);
      }
      if (solved) return solved;
      if (this.aborted) return null;
      if (survivors.length === 0) return null;
      if (survivors.length === 1) return this.dfs(survivors[0], new Uint8Array(this.H), new Uint8Array(this.W));
      // Cells every survivor agrees on are forced in the parent.
      let forced = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0][i];
        if (v === UNKNOWN) continue;
        let same = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s][i] !== v) {
            same = false;
            break;
          }
        }
        if (same) {
          grid[i] = v;
          forced++;
        }
      }
      if (forced > 0) return this.dfs(grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
      for (const child of survivors) {
        const r = this.dfs(child, new Uint8Array(this.H), new Uint8Array(this.W));
        if (r) return r;
        if (this.aborted) return null;
      }
      return null;
    }
    // Too many placements: branch on the line's first unknown cell.
    let cell = -1;
    for (let i = 0; i < L; i++) {
      if (buf[i] === UNKNOWN) {
        cell = line.row ? line.idx * this.W + i : i * this.W + line.idx;
        break;
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = v;
      const rd = new Uint8Array(this.H);
      const cd = new Uint8Array(this.W);
      rd[(cell / this.W) | 0] = 1;
      cd[cell % this.W] = 1;
      const r = this.dfs(child, rd, cd);
      if (r) return r;
      if (this.aborted) return null;
    }
    return null;
    }
  }

  /**
   * Probe every unknown cell of `grid` both ways, with propagation: a value
   * that contradicts is ruled out, and cells both trials agree on are
   * fixed. Stops starting new cells once `cap` work is spent, so the cost
   * stays bounded; stops early when a pass moves nothing. Returns a solved
   * grid, 'restart' when cells were forced (the caller re-propagates),
   * 'dead' when the grid has no solution, or null when nothing was forced.
   */
  private probeGrid(grid: Int8Array, cap: number): Int8Array | 'restart' | 'dead' | null {
    let anyMoved = false;
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.aborted || this.work > cap) return anyMoved || moved ? 'restart' : null;
        const r = this.probeCell(grid, cell);
        if (r instanceof Int8Array) return r;
        if (r === -1) return 'dead';
        if (r === 1) moved = true;
      }
      anyMoved = anyMoved || moved;
      if (!moved) break;
    }
    return anyMoved ? 'restart' : null;
  }

  /**
   * Probe one unknown cell both ways on `grid` (changed in place when a
   * value is forced). Returns a solved grid, or 1 when cells were forced,
   * 0 when nothing moved, -1 when both values contradict (dead branch).
   * The caller re-propagates `grid` afterwards when 1 is returned.
   */
  private probeCell(grid: Int8Array, cell: number): Int8Array | number {
    let solved: Int8Array | null = null;
    let contra = 0;
    const trials: { g: Int8Array; ch: Int32Array }[] = [];
    for (const v of [FILLED, EMPTY]) {
      const g = v === FILLED ? this.trialA : this.trialB;
      g.set(grid);
      g[cell] = v;
      const rd = new Uint8Array(this.H);
      const cd = new Uint8Array(this.W);
      rd[(cell / this.W) | 0] = 1;
      cd[cell % this.W] = 1;
      const st = this.propagate(g, rd, cd);
      if (st === 'solved') solved = g.slice();
      else if (st === 'contradiction') contra++;
      else trials.push({ g, ch: this.changed.slice(0, this.changedLen) });
      if (this.aborted) return 0;
    }
    if (solved) return solved;
    if (contra === 2) return -1;
    if (contra === 1) {
      grid.set(trials[0].g);
      return 1;
    }
    if (trials.length === 2) {
      let moved = false;
      for (const t of trials) {
        const other = t === trials[0] ? trials[1] : trials[0];
        for (let k = 0; k < t.ch.length; k++) {
          const i = t.ch[k];
          if (grid[i] === UNKNOWN && other.g[i] !== UNKNOWN && other.g[i] === t.g[i]) {
            grid[i] = t.g[i];
            moved = true;
          }
        }
      }
      return moved ? 1 : 0;
    }
    return 0;
  }

  /** Solve; returns the grid (solved when possible, else best effort). */
  solve(): Int8Array {
    const dbg = process.env.NG_DEBUG ? (m: string) => console.error(m) : null;
    const unk = (): number => {
      let n = 0;
      for (const c of this.grid) if (c === UNKNOWN) n++;
      return n;
    };
    const d = this.allDirty();
    const status = this.propagate(this.grid, d.rowDirty, d.colDirty);
    if (dbg) dbg(`propagate: ${status} work=${this.work} unknown=${unk()}`);
    if (status === 'solved') return this.grid;
    if (status === 'contradiction' || this.aborted) return this.grid;
    const pr = this.probeGrid(this.grid, 150000);
    if (dbg) dbg(`probeGrid: work=${this.work} unknown=${unk()} aborted=${this.aborted} solved=${pr instanceof Int8Array}`);
    if (pr instanceof Int8Array) return pr;
    if (this.aborted) return this.grid;
    const found = this.dfs(this.grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
    if (dbg) dbg(`dfs: work=${this.work} unknown=${unk()} aborted=${this.aborted} solved=${!!found}`);
    return found ?? this.grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, workBudgetFor(puzzle));
  const grid = solver.solve();
  if (process.env.NG_DEBUG) {
    let unk = 0;
    for (const c of grid) if (c === UNKNOWN) unk++;
    console.error(`${id} ${puzzle.width}x${puzzle.height} work=${solver.work} aborted=${solver.aborted} unknown=${unk}`);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
