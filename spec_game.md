# Conway's Game of Life — Neural Network Training Data Collector

## Overview

A Python CLI application implementing a two-player competitive Conway's Game of Life. Two players alternate placing cells of their own colour onto a shared board. Once both players have exhausted their cell budget, the simulation runs for 100 generations. The player with the most living cells of their colour at the end wins. Each game is saved to a CSV file to build a training dataset for a self-play policy network.

---

## Goals

- Implement a two-player competitive Conway's Game of Life with alternating placement
- Players react to each other's placements in real time before the simulation runs
- Simulate 100 generations using the two-colour rules from `life.py`
- Score each player by their own colour's cell count at generation 100
- Log every game (full placement sequence + final scores) to CSV for RL training

---

## Tech Stack

- **Python 3**
- **numpy** for fast grid operations
- **csv** (stdlib) for saving training data

---

## Configuration Constants

All tuneable parameters must be defined as named constants at the top of the file so they are trivially easy to change. The rest of the implementation must reference only these constants — no magic numbers.

```python
GRID_SIZE = 20          # board is always square (GRID_SIZE x GRID_SIZE)
CELL_BUDGET = 20
NUM_GENERATIONS = 128
TIE_WINNER = 'second'   # which player wins on equal score: 'first' or 'second'
OUTPUT_FILE = "training_data.csv"
```

---

## Interaction Model

The app runs entirely in the terminal. Two players share a keyboard. No animation during simulation — placement is interactive, simulation is instant.

### 1. Placement Phase
- The board is printed as a 2D ASCII grid with row/col indices along the edges
- Symbols: `.` dead, `G` green (player 1), `R` red (player 2)
- Players alternate turns, one cell per turn. The first-mover alternates between games — green goes first in game 1, red goes first in game 2, and so on. The HUD displays which colour is moving first this game.
- On their turn a player enters a coordinate as `row,col` (e.g. `25,10`)
- A player may not place on a cell already occupied by either colour
- After each placement the board is reprinted in-place using ANSI escape codes
- The HUD shows: whose turn it is, and cells remaining for each player
- Neither player can undo a placement once made
- When both players have placed all `CELL_BUDGET` cells, the placement phase ends automatically and simulation begins

### 2. Simulation Phase
- Runs silently at full speed using numpy
- Two-colour Conway rules from `life.py` are used (see Grid Implementation section)
- After `NUM_GENERATIONS` steps the results are printed immediately

### 3. Results Phase
- Terminal prints the final board state
- Terminal prints: `Green: N cells   Red: N cells   Winner: X` (on a tie, the second-mover wins)
- Player is prompted: `[s] Save & play again  [q] Quit`
- **s** appends the game to the CSV and restarts placement
- **q** exits without saving

---

## Conway's Game of Life Rules — Two-Colour Variant

Applied to a finite square grid with dead boundary conditions (cells outside the boundary are treated as dead). Each cell has a colour (green or red) or is dead.

1. A live cell survives if it has 2 or 3 live neighbours **of the same colour**
2. A dead cell is born green if it has exactly 3 green neighbours and fewer than 3 red neighbours
3. A dead cell is born red if it has exactly 3 red neighbours and fewer than 3 green neighbours
4. All other live cells die; all other dead cells stay dead

This matches the logic in `life.py`.

---

## Training Data Format

Each completed game appends one row to `OUTPUT_FILE`. The schema is designed to support RL training of a policy network that makes alternating placement decisions.

- **`first_mover`**: `green` or `red` — which colour placed first this game
- **`green_cell_0` … `green_cell_N`**: flattened final green initial board (GRID_SIZE², row-major, 0 or 1)
- **`red_cell_0` … `red_cell_N`**: flattened final red initial board (GRID_SIZE², row-major, 0 or 1)
- **`move_0` … `move_K`**: the full alternating placement sequence as flat cell indices (green move, red move, green move, …). K = 2 × CELL_BUDGET moves total.
- **`green_score`**: green cell count after NUM_GENERATIONS
- **`red_score`**: red cell count after NUM_GENERATIONS
- **`winner`**: `green` or `red` — on a tie, the second-mover wins

The file is appended to (not overwritten) so multiple sessions accumulate data. All rows in a single CSV must use the same GRID_SIZE and CELL_BUDGET.

---

## ASCII Grid Display

- `.` for dead cells, `G` for green cells, `R` for red cells
- Row and column indices printed along the edges for easy coordinate entry
- Grid is reprinted after every placement using ANSI escape codes so it renders in-place rather than scrolling

---

## File Structure

```
/
├── main.py          # entry point, game loop, CLI interaction
├── grid.py          # Grid class: adapted from life.py (see below)
├── data_logger.py   # DataLogger class: CSV append logic
├── tests.py         # all test cases (see Test Cases section)
└── training_data.csv  # created on first save
```

---

## Grid Implementation — Adapting life.py

The file `life.py` is provided as the basis for `grid.py`. It contains a working numpy-based two-colour Conway's Game of Life with a vectorized `count_neighbors` kernel. Adapt it as follows:

- **Keep the two-colour logic** — it is exactly what is needed
- **Replace the `Cell` class**: remove it entirely. The board state should be two plain `np.bool_` arrays of shape `(GRID_SIZE, GRID_SIZE)` — one for green, one for red. This eliminates the slow cell-list rebuild loop at the end of each generation.
- **Replace `Board.size`** with the `GRID_SIZE` constant
- **Keep `count_neighbors`** as-is — it operates on a single 2D array and is correct for both colour planes
- The `step()` method should update both arrays in-place and return nothing

The resulting `Grid` class should expose:
- `Grid(size)` — construct an empty grid
- `grid.green` / `grid.red` — the two `np.bool_` arrays, directly writable for placement
- `grid.step()` — advance one generation using two-colour rules
- `grid.count_alive(colour)` — return living cell count for `'green'` or `'red'`
- `grid.is_empty(row, col)` — return True if cell is unoccupied by either colour

---

## Startup Validation

On launch, before any game state is initialised, assert that the configured constants are coherent. If any check fails, raise a descriptive exception and exit immediately — do not start the game.

```python
if CELL_BUDGET * 2 > GRID_SIZE * GRID_SIZE:
    raise ValueError(
        f"Configuration error: combined cell budget ({CELL_BUDGET * 2}) "
        f"exceeds total board cells ({GRID_SIZE * GRID_SIZE}). "
        f"Reduce CELL_BUDGET or increase GRID_SIZE."
    )
```

---



## Test Cases

All tests live in `tests.py` and use Python's built-in `unittest` framework. Running `python tests.py` should execute all cases and report pass/fail. Tests must not write to `training_data.csv` — use a temporary file for any CSV tests and clean it up on teardown.

### Grid / Conway Logic

- **Still life**: place a 2x2 block of green cells, run 1 generation, assert the block is unchanged.
- **Blinker oscillator**: place a horizontal line of 3 green cells, run 1 generation, assert they have rotated to vertical. Run a second generation, assert they are horizontal again.
- **Glider**: place a standard glider, run 4 generations, assert it has moved one cell diagonally and is otherwise identical in shape.
- **Underpopulation**: place a single isolated green cell, run 1 generation, assert it is dead.
- **Overpopulation**: place a 3x3 block of green cells, run 1 generation, assert the centre cell is dead (8 neighbours).
- **Boundary conditions**: place cells on the edge and corner of the board, assert they do not wrap and boundary neighbours are treated as dead.
- **Empty board**: run `NUM_GENERATIONS` generations on an empty board, assert it remains empty throughout.

### Two-Colour Specific

- **Independent survival**: place a 2x2 green block and a 2x2 red block far apart, run 1 generation, assert both survive independently.
- **Birth conflict**: construct a dead cell with exactly 3 green neighbours and exactly 3 red neighbours, run 1 generation, assert the cell remains dead.
- **Clean green birth**: dead cell with 3 green neighbours and 0 red, assert it is born green.
- **Clean red birth**: dead cell with 3 red neighbours and 0 green, assert it is born red.
- **Cross-colour no survival**: place a green cell whose only neighbours are red, assert it dies (same-colour neighbour count below threshold).

### Game Logic

- **Placement on occupied cell**: attempt to place on an already-occupied cell, assert it is rejected.
- **Budget enforcement**: attempt to place a `CELL_BUDGET + 1`th cell, assert it is rejected.
- **Startup validation**: instantiate the game with `CELL_BUDGET = 300` and `GRID_SIZE = 20`, assert a `ValueError` is raised before the game starts.
- **Alternating turns**: simulate a full placement phase programmatically, assert the move log strictly alternates colours and has exactly `CELL_BUDGET * 2` entries.
- **First-mover alternation**: simulate two games, assert game 1 records `first_mover = green` and game 2 records `first_mover = red`.

### Scoring

- **Score accuracy**: after simulation on a small known board, manually verify cell counts and assert `count_alive()` matches for both colours.
- **Tie-breaking**: construct an end state with equal green and red counts, assert the second-mover is recorded as winner.
- **Winner recorded correctly**: run a game where green clearly wins, assert `winner = green` in the output.

### Data Logging

- **CSV created on first save**: assert the file does not exist before the first save and does exist after.
- **CSV appends not overwrites**: save two games, assert the CSV has exactly 2 data rows plus the header.
- **CSV schema**: assert the header has exactly `GRID_SIZE² * 2 + CELL_BUDGET * 2 + 4` columns (`green_cell_*`, `red_cell_*`, `move_*`, `first_mover`, `green_score`, `red_score`, `winner`).
- **Flattening order**: place a single green cell at `(0, 1)`, assert `green_cell_1 = 1` and all other `green_cell_*` values are `0` in the saved row.

---

## Open Questions

- **Board full edge case**: ~~Resolved~~ — see Startup Validation section.
- **First-mover advantage**: ~~Resolved~~ — see Interaction Model and Training Data Format.
- **Tie-breaking**: ~~Resolved for now~~ — on a tie the second-mover wins by default. This is genuinely ambiguous (second-mover may actually have an information advantage from reacting to placements) so this should be a named constant `TIE_WINNER = 'second'` that is easy to revisit once real game data exists.
- **Board size vs budget ratio**: ~~Resolved~~ — 20x20 board with 20 cells per player (10% occupancy). Dense enough for regular pattern interaction, small enough for fast training (400-element input vector).

---

## Notes for the Neural Network Phase (future)

The long-term goal is a self-play policy network where two neural network agents alternate placing cells and train against each other.

- **Input**: the current board state — two `GRID_SIZE × GRID_SIZE` planes (one per colour), plus whose turn it is. Shape: `(2, GRID_SIZE, GRID_SIZE)`. A CNN is the natural architecture given the spatial structure.
- **Policy head output**: a probability distribution over all `GRID_SIZE²` cells — the network picks where to place next
- **Value head output**: a scalar estimating the expected outcome from the current position (win/loss/draw), enabling Actor-Critic / AlphaZero-style training
- **Training signal**: self-play — winning moves are reinforced, losing moves are discouraged. Train against a pool of past network versions for stability.
- **The move sequence** stored in the CSV (`move_0` … `move_K`) is what enables behavioural cloning as a pretraining step before self-play begins
- All data in one CSV must use the same `GRID_SIZE` and `CELL_BUDGET`
