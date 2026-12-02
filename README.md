# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/kokowode112/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/kokowode112/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty. One program answers all 10 puzzles of a set in a single run.

## How it works

- **Exact line solving**: forward/backward dynamic programming over each row and column computes the cells every consistent placement agrees on, propagated to a fixed point with dirty-line tracking.
- **Probing**: every unknown cell is tried both ways with propagation; a value that contradicts is ruled out, and cells both trials agree on are fixed. Probing runs at the root and at every search node, bounded by a deterministic work budget.
- **Search**: depth-first search branching on the most constrained line — whole-line placements when the line has few of them, otherwise a single cell — with propagation after every decision and survivor intersection.
- **Deterministic**: work is budgeted by counting line solves, never by the clock, so two runs write identical bytes.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). Node 22, no dependencies, no network.

## Practice set

Solves 6 of the 10 practice puzzles (all four 15–30 puzzles and both 40–50 puzzles) for a practice score of 600,000, in ~10 s for the whole set — well inside the 60 s wall. The four 60–70 puzzles fail fast on a small work budget: line probing barely moves those, so the solver spends its budget where it can win instead of burning the shared wall.
