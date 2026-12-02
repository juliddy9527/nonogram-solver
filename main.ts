// Nonogram solver: exact line propagation (dynamic programming over each line's
// clue placements) iterated to a fixpoint, plus depth-first search on top of it.
// All budgeting is by deterministic work counts (line solves and search nodes),
// never by the clock, so two executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Scratch buffers for the line solver, sized for the largest line (70 cells,
// at most 35 blocks). Reused by every call; the solver is single-threaded.
const MAXN = 72;
const MAXK = 40;
const STRIDE = MAXK + 1;
const tabP = new Uint8Array((MAXN + 1) * STRIDE);
const tabS = new Uint8Array((MAXN + 1) * STRIDE);
const tabF = new Uint8Array((MAXN + 1) * STRIDE);
const cantFill = new Int32Array(MAXN + 1);
const fillDiff = new Int32Array(MAXN + 2);
const lineCells = new Int8Array(MAXN);

// Solve one line exactly: cells holds n states, clue the block lengths.
// Mutates cells with every value that holds in all consistent completions.
// Returns the number of cells changed, or -1 on contradiction.
function solveLine(cells, n, clue) {
  const k = clue.length;
  if (k === 0) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return -1;
      if (cells[i] === UNKNOWN) { cells[i] = EMPTY; changed++; }
    }
    return changed;
  }
  // cantFill[i] = number of cells before i that may not be filled.
  cantFill[0] = 0;
  for (let i = 0; i < n; i++) cantFill[i + 1] = cantFill[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (s, len) => s + len <= n && cantFill[s + len] - cantFill[s] === 0;

  // tabP[i][j]: the first i cells can be completed with the first j blocks and
  // cell i-1 is empty (or i is 0): we stand at i, free to start block j.
  // tabS[i][j]: cells i..n-1 can be completed with blocks j..k-1, standing at i.
  tabP.fill(0, 0, (n + 1) * STRIDE);
  tabS.fill(0, 0, (n + 1) * STRIDE);
  tabF.fill(0, 0, (n + 1) * STRIDE);
  tabP[0] = 1;
  const endOk = new Uint8Array(MAXK + 1);
  for (let i = 0; i <= n; i++) {
    const base = i * STRIDE;
    for (let j = 0; j <= k; j++) {
      if (!tabP[base + j]) continue;
      if (i < n && cells[i] !== FILLED) tabP[base + STRIDE + j] = 1;
      if (j < k) {
        const len = clue[j];
        if (fits(i, len)) {
          const e = i + len;
          // tabF[e][j+1]: block j ends flush at e-1 (no separator consumed yet).
          tabF[e * STRIDE + j + 1] = 1;
          if (e === n) endOk[j + 1] = 1;
          else if (cells[e] !== FILLED) tabP[(e + 1) * STRIDE + j + 1] = 1;
        }
      }
    }
  }
  tabS[n * STRIDE + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * STRIDE;
    const next = base + STRIDE;
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (cells[i] !== FILLED && tabS[next + j]) ok = 1;
      if (!ok && j < k) {
        const len = clue[j];
        if (fits(i, len)) {
          const e = i + len;
          if (e === n) { if (j + 1 === k) ok = 1; }
          else if (cells[e] !== FILLED && tabS[(e + 1) * STRIDE + j + 1]) ok = 1;
        }
      }
      tabS[base + j] = ok;
    }
  }
  if (!tabP[n * STRIDE + k] && !endOk[k]) return -1;

  // Which cells can be filled: mark every placement of every block that some
  // full completion uses, with a difference array.
  fillDiff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!tabP[s * STRIDE + j] || !fits(s, len)) continue;
      const e = s + len;
      if (e === n) { if (j + 1 !== k) continue; }
      else if (cells[e] === FILLED || !tabS[(e + 1) * STRIDE + j + 1]) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let changed = 0;
  let fillable = 0;
  for (let i = 0; i < n; i++) {
    fillable += fillDiff[i];
    const canFill = fillable > 0;
    let canEmpty = false;
    if (cells[i] !== FILLED) {
      const base = i * STRIDE;
      const next = base + STRIDE;
      for (let j = 0; j <= k; j++) {
        if ((tabP[base + j] || tabF[base + j]) && tabS[next + j]) { canEmpty = true; break; }
      }
    }
    const v = cells[i];
    if (!canFill && !canEmpty) return -1;
    if (v === FILLED && !canFill) return -1;
    if (v === EMPTY && !canEmpty) return -1;
    if (v === UNKNOWN) {
      if (!canEmpty) { cells[i] = FILLED; changed++; }
      else if (!canFill) { cells[i] = EMPTY; changed++; }
    }
  }
  return changed;
}

// A puzzle being solved: grid plus the propagation/search machinery.
class Solver {
  constructor(width, height, rowClues, colClues) {
    this.w = width;
    this.h = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(width * height);
    this.unknowns = width * height;
    this.lineBudget = 0;   // line solves still allowed (search-wide)
    this.nodeBudget = 0;   // branch nodes still allowed
    this.outOfBudget = false;
    // Branch value order: filled first when the clues fill at least half.
    let filled = 0;
    for (const c of rowClues) for (const b of c) filled += b;
    this.filledFirst = filled * 2 >= width * height;
  }

  // Propagate from the given seed lines (indices: rows 0..h-1, cols h..h+w-1).
  // Returns 1 solved, 0 stuck, -1 contradiction. On budget exhaustion it stops
  // early, leaves a consistent partial grid and returns 0 with outOfBudget set.
  propagate(seeds) {
    const { w, h, grid } = this;
    const inQueue = new Uint8Array(h + w);
    const queue = [];
    for (const s of seeds) {
      if (!inQueue[s]) { inQueue[s] = 1; queue.push(s); }
    }
    while (queue.length) {
      const line = queue.pop();
      inQueue[line] = 0;
      if (this.lineBudget <= 0) { this.outOfBudget = true; return 0; }
      this.lineBudget--;
      const isRow = line < h;
      const idx = isRow ? line : line - h;
      const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
      const n = isRow ? w : h;
      if (isRow) {
        const off = idx * w;
        for (let i = 0; i < n; i++) lineCells[i] = grid[off + i];
      } else {
        for (let i = 0; i < n; i++) lineCells[i] = grid[i * w + idx];
      }
      const changed = solveLine(lineCells, n, clue);
      if (changed < 0) return -1;
      if (changed > 0) {
        if (isRow) {
          const off = idx * w;
          for (let i = 0; i < n; i++) {
            if (lineCells[i] !== grid[off + i]) {
              grid[off + i] = lineCells[i];
              this.unknowns--;
              const cross = h + i;
              if (!inQueue[cross]) { inQueue[cross] = 1; queue.push(cross); }
            }
          }
        } else {
          for (let i = 0; i < n; i++) {
            if (lineCells[i] !== grid[i * w + idx]) {
              grid[i * w + idx] = lineCells[i];
              this.unknowns--;
              const cross = i;
              if (!inQueue[cross]) { inQueue[cross] = 1; queue.push(cross); }
            }
          }
        }
      }
    }
    return this.unknowns === 0 ? 1 : 0;
  }

  // Pick a branch cell: in the line with the fewest unknowns, the unknown cell
  // whose crossing line has the fewest unknowns. Returns -1 when solved.
  branchCell() {
    const { w, h, grid } = this;
    let bestLine = -1;
    let bestCount = Infinity;
    const rowCount = new Int32Array(h);
    const colCount = new Int32Array(w);
    for (let r = 0; r < h; r++) {
      let c = 0;
      const off = r * w;
      for (let x = 0; x < w; x++) if (grid[off + x] === UNKNOWN) c++;
      rowCount[r] = c;
      if (c > 0 && c < bestCount) { bestCount = c; bestLine = r; }
    }
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let r = 0; r < h; r++) if (grid[r * w + x] === UNKNOWN) c++;
      colCount[x] = c;
      if (c > 0 && c < bestCount) { bestCount = c; bestLine = h + x; }
    }
    if (bestLine < 0) return -1;
    let cell = -1;
    let cellScore = Infinity;
    if (bestLine < h) {
      const r = bestLine;
      const off = r * w;
      for (let x = 0; x < w; x++) {
        if (grid[off + x] === UNKNOWN && colCount[x] < cellScore) {
          cellScore = colCount[x];
          cell = off + x;
        }
      }
    } else {
      const x = bestLine - h;
      for (let r = 0; r < h; r++) {
        if (grid[r * w + x] === UNKNOWN && rowCount[r] < cellScore) {
          cellScore = rowCount[r];
          cell = r * w + x;
        }
      }
    }
    return cell;
  }

  // One probing round over the current (propagated, stuck) state: for each
  // unknown cell, tentatively set each value on a copy and propagate. A value
  // that contradicts is impossible, so the other value is fixed in the real
  // grid (and propagated). A cell that both branches agree on is fixed too
  // (consensus). Returns 1 solved, -1 contradiction, 0 no contradiction found
  // (progress may still have been made through consensus fixes).
  probeRound() {
    const { w, h } = this;
    let anyFix = false;
    for (let cell = 0; cell < this.grid.length; cell++) {
      if (this.grid[cell] !== UNKNOWN) continue;
      if (this.lineBudget <= 0) { this.outOfBudget = true; return 0; }
      const row = (cell / w) | 0;
      const col = cell % w;
      const baseGrid = this.grid;
      const baseUnknowns = this.unknowns;
      const branchGrids = [];
      let forced = 0;
      for (const value of [FILLED, EMPTY]) {
        const child = baseGrid.slice();
        child[cell] = value;
        this.grid = child;
        this.unknowns = baseUnknowns - 1;
        const st = this.propagate([row, h + col]);
        if (st === 1) { this.unknowns = 0; return 1; } // this branch solved it
        branchGrids.push(st === -1 ? null : child);
        if (st === -1) forced = value === FILLED ? EMPTY : FILLED;
        if (this.outOfBudget) { this.grid = baseGrid; this.unknowns = baseUnknowns; return 0; }
      }
      this.grid = baseGrid;
      this.unknowns = baseUnknowns;
      if (forced) {
        const child = baseGrid.slice();
        child[cell] = forced;
        this.grid = child;
        this.unknowns = baseUnknowns - 1;
        const st = this.propagate([row, h + col]);
        if (st === -1) return -1;
        anyFix = true;
        if (st === 1) return 1;
        continue;
      }
      // Consensus: cells both branches set to the same value hold in every
      // solution, so they can be fixed in the real grid.
      const [g1, g2] = branchGrids;
      if (g1 && g2) {
        const child = baseGrid.slice();
        let n = 0;
        for (let i = 0; i < child.length; i++) {
          if (child[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g2[i]) {
            child[i] = g1[i];
            n++;
          }
        }
        if (n > 0) {
          this.grid = child;
          this.unknowns = baseUnknowns - n;
          const seeds = [];
          for (let r = 0; r < h; r++) seeds.push(r);
          for (let c = 0; c < w; c++) seeds.push(h + c);
          const st = this.propagate(seeds);
          if (st === -1) return -1;
          anyFix = true;
          if (st === 1) return 1;
        }
      }
    }
    return anyFix ? 0 : 0;
  }

  // Probe until a full round fixes nothing (or the budget runs out).
  // Returns 1 solved, -1 contradiction, 0 stuck.
  probeAll() {
    for (;;) {
      const before = this.unknowns;
      const st = this.probeRound();
      if (st !== 0) return st;
      if (this.unknowns === 0) return 1;
      if (this.unknowns >= before || this.outOfBudget) return 0;
    }
  }

  // Depth-first search over the current (already propagated, stuck) state.
  // On success this.grid holds a full solution and it returns true.
  search(depth) {
    if (depth === 0 || this.unknowns <= 900) {
      const pst = this.probeAll();
      if (pst === 1) return true;
      if (pst === -1) return false;
      if (this.outOfBudget) return false;
    }
    const cell = this.branchCell();
    if (cell < 0) return true;
    if (this.nodeBudget <= 0) { this.outOfBudget = true; return false; }
    this.nodeBudget--;
    const { w, h } = this;
    const row = (cell / w) | 0;
    const col = cell % w;
    const savedGrid = this.grid;
    const savedUnknowns = this.unknowns;
    const first = this.filledFirst ? FILLED : EMPTY;
    const second = this.filledFirst ? EMPTY : FILLED;
    for (const value of [first, second]) {
      const child = savedGrid.slice();
      child[cell] = value;
      this.grid = child;
      this.unknowns = savedUnknowns - 1;
      const st = this.propagate([row, h + col]);
      if (st === 1) return true;
      if (st === 0 && !this.outOfBudget) {
        if (this.search(depth + 1)) return true;
      }
      if (this.outOfBudget) {
        // Keep the deepest partial state we have reached and stop.
        if (st === 0) return false;
        this.grid = savedGrid;
        this.unknowns = savedUnknowns;
        return false;
      }
    }
    this.grid = savedGrid;
    this.unknowns = savedUnknowns;
    return false;
  }

  solve(lineCap, nodeCap) {
    this.lineBudget = lineCap;
    this.nodeBudget = nodeCap;
    const seeds = [];
    for (let i = 0; i < this.h + this.w; i++) seeds.push(i);
    const st = this.propagate(seeds);
    if (st === 1) return true;
    if (st === -1) return false; // cannot happen: a solution exists
    if (this.outOfBudget) return false;
    return this.search(0);
  }
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c]));
  return { w, h, rowClues, colClues };
}

function gridText(solver) {
  const { w, h, grid } = solver;
  const rows = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    const off = r * w;
    for (let x = 0; x < w; x++) s += grid[off + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Work budgets, in line solves and branch nodes, drawn from one set-wide pool
// so the worst case stays well inside the sandbox wall on one CPU. The pool
// counts line solves; at the measured cost of the line solver the whole pool
// is roughly 25-30 seconds of single-CPU work.
const POOL_LINES = 1150000;
const MIN_GRANT = 20000;

function tierOf(area) {
  return area <= 800 ? 0 : area <= 2600 ? 1 : 2;
}
function capFor(tier, densityRank) {
  if (tier === 0) return 80000;
  if (tier === 1) return 260000;
  return [320000, 200000, 150000, 130000][Math.min(densityRank, 3)];
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function main() {
  const ids = readdirSync(I).sort();
  const puzzles = [];
  for (const id of ids) {
    try {
      const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
      let filled = 0;
      for (const c of p.rowClues) for (const b of c) filled += b;
      puzzles.push({ id, ...p, density: filled / (p.w * p.h) });
    } catch {
      puzzles.push({ id, broken: true, density: 0 });
    }
  }
  // Cheap puzzles first: bank them before spending work on the large ones.
  // Inside the large tier, higher clue density goes first: denser puzzles are
  // the ones probing can ignite.
  const order = puzzles
    .map((p, i) => i)
    .filter((i) => !puzzles[i].broken)
    .sort((a, b) => {
      const pa = puzzles[a], pb = puzzles[b];
      const ta = tierOf(pa.w * pa.h), tb = tierOf(pb.w * pb.h);
      if (ta !== tb) return ta - tb;
      if (ta === 2 && pa.density !== pb.density) return pb.density - pa.density;
      return pa.w * pa.h - pb.w * pb.h || a - b;
    });
  const bigRank = new Map();
  let rank = 0;
  for (const i of order) {
    if (tierOf(puzzles[i].w * puzzles[i].h) === 2) bigRank.set(i, rank++);
  }
  const answers = new Array(puzzles.length);
  let pool = POOL_LINES;
  for (let oi = 0; oi < order.length; oi++) {
    const i = order[oi];
    const p = puzzles[i];
    const solver = new Solver(p.w, p.h, p.rowClues, p.colClues);
    try {
      const tier = tierOf(p.w * p.h);
      const reserve = MIN_GRANT * (order.length - oi - 1);
      const grant = Math.max(MIN_GRANT, Math.min(capFor(tier, bigRank.get(i) ?? 0), pool - reserve));
      solver.solve(grant, (grant / 15 | 0) + 300);
      pool -= grant - solver.lineBudget;
    } catch {
      // Any failure still answers in format from the partial grid.
    }
    answers[i] = gridText(solver);
  }
  for (let i = 0; i < puzzles.length; i++) {
    const p = puzzles[i];
    mkdirSync(join(O, p.id), { recursive: true });
    let text = answers[i];
    if (text === undefined) {
      // Unparseable input: still try to answer in format from the header.
      try {
        const head = readFileSync(join(I, p.id, 'puzzle.txt'), 'utf8').split('\n')[0];
        const [w, h] = head.split(' ').map(Number);
        text = ('.'.repeat(w) + '\n').repeat(h);
      } catch {
        continue;
      }
    }
    writeFileSync(join(O, p.id, 'solution.txt'), text);
  }
}

main();
