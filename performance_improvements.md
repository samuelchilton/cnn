# Performance Improvement Options

## 1. Batch Network Forward Passes

**Impact: High — estimated 5–10× speedup on self-play**

### The problem
`self_play.py` currently calls `select_move()` once per placement, which triggers one network forward pass per call. With `CELL_BUDGET=80` and `GAMES_PER_ITERATION=128`, that is:

```
80 moves × 2 players × 128 games = 20,480 forward passes per iteration
```

Each forward pass processes a single `(1, 3, 20, 20)` tensor. Neural networks on CPU (and GPU) are heavily optimised for large batches — processing 256 inputs at once is not 256× slower than processing 1, it is often only 2–3× slower due to parallelism in the underlying matrix operations.

### The fix
Restructure the game loop so that instead of alternating one move at a time, all games advance in lockstep:

1. For each move step `i` (0 to `CELL_BUDGET * 2 - 1`):
   - Collect the board state tensor for all 128 games simultaneously → one `(128, 3, 20, 20)` tensor
   - Run a single forward pass → `(128, 400)` logits
   - Apply masking and sampling per-game to get 128 move indices
   - Apply all 128 moves to their respective grids

This keeps the same game logic but replaces 128 individual forward passes with one batched pass per move step.

### Files that would change
- **`self_play.py`** — `SelfPlayRunner.run_games()` would need to manage a list of `Grid` instances in parallel and build batched tensors. `run_game()` as a standalone function may no longer be the primary code path. The `board_to_tensor` and `select_move` helpers would need batched equivalents.

### Complexity
Moderate. The game loop logic becomes more involved since you need to track per-game state (move counts, which player is active, whether the game has ended) across all 128 games simultaneously. The Conway simulation at the end can already be vectorised (see improvement #3).

---

## 2. Parallelise Self-Play Across CPU Cores

**Impact: Medium — roughly linear speedup up to number of physical cores**

### The problem
The 128 games per iteration are played sequentially even though they are entirely independent of each other. On a machine with 8 cores, 7 of them sit idle during self-play.

### The fix
Use Python's `multiprocessing` module to distribute games across worker processes. Each worker receives a copy of the network weights, plays a subset of games, and returns the experience tuples.

```python
from multiprocessing import Pool

def run_game_worker(args):
    weights, game_indices = args
    net = PolicyNetwork()
    net.load_state_dict(weights)
    net.eval()
    # run games and return experiences
    ...

with Pool(processes=os.cpu_count()) as pool:
    results = pool.map(run_game_worker, chunks)
```

### Why `multiprocessing` and not `threading`
Python's Global Interpreter Lock (GIL) prevents true CPU parallelism with threads. `multiprocessing` spawns separate processes that each have their own Python interpreter, bypassing the GIL entirely.

### Files that would change
- **`self_play.py`** — `SelfPlayRunner.run_games()` would be rewritten to distribute work across a process pool. The worker function needs to be a module-level function (not a method) to be picklable by `multiprocessing`.
- **`trainer.py`** — May need to explicitly move the network to CPU before passing weights across processes, and reassemble experience lists from worker results.

### Complexity
Moderate to high. The main complications are:
- PyTorch tensors and network weights must be serialised (pickled) to pass between processes, which has overhead. For small networks this is fast; for large ones it can negate the benefit.
- The experience tuples returned by workers contain tensors, which also need to be serialised and deserialised.
- Worker processes each need to import all modules, adding startup overhead for short-running jobs.

---

## 3. Vectorise the Conway Simulation Across Games

**Impact: Medium — makes the simulation phase nearly free**

### The problem
After all placements are made, `grid.step()` is called `NUM_GENERATIONS=128` times for each game, sequentially. Each call operates on a `(20, 20)` numpy array. With 128 games per iteration, that is 128 independent simulations running one after another.

### The fix
Stack all 128 grids into a `(128, 20, 20)` array and apply the Conway update rules across all games simultaneously using numpy broadcasting. The neighbour-counting kernel in `grid.py` (`_count_neighbors`) only uses numpy operations and is straightforward to extend to a batch dimension:

```python
# Current: operates on (20, 20)
n[1:, 1:] += g[:-1, :-1]

# Batched: operates on (128, 20, 20)
n[:, 1:, 1:] += g[:, :-1, :-1]
```

All 128 generations of all 128 games would run as a single numpy operation per generation step, rather than 128 sequential calls.

### Files that would change
- **`grid.py`** — Add a `BatchGrid` class (or extend `Grid`) that holds a `(batch, 20, 20)` array and implements a batched `step()` method.
- **`self_play.py`** — `SelfPlayRunner.run_games()` would use `BatchGrid` for the simulation phase after all placements are complete.

### Complexity
Low to moderate. The numpy operations are straightforward to extend to a batch dimension. The main complication is that placement still needs to happen one game at a time during the placement phase (since games have different board states), so `BatchGrid` is only useful for the simulation phase unless improvement #1 is also implemented.

---

## 4. Pre-Allocate Tensors in `board_to_tensor`

**Impact: Low to medium — reduces memory allocation overhead**

### The problem
`board_to_tensor` in `self_play.py` allocates new numpy arrays and a new torch tensor on every call:

```python
planes = np.stack([own, opp, turn_plane], axis=0)
return torch.from_numpy(planes).unsqueeze(0)
```

With 20,480 calls per iteration, this creates and discards 20,480 temporary arrays. Memory allocation and garbage collection add up, particularly on systems with memory pressure.

### The fix
Pre-allocate a single `(1, 3, 20, 20)` float32 tensor at the start of a game (or iteration) and write into it in-place on every call rather than creating a new one. The tensor's memory is reused rather than reallocated each time.

```python
buffer = torch.zeros(1, 3, GRID_SIZE, GRID_SIZE)

def board_to_tensor_inplace(grid, current_colour, first_mover_colour, out):
    # write into out directly instead of allocating
    ...
```

### Files that would change
- **`self_play.py`** — `board_to_tensor` would accept an optional pre-allocated output buffer. `SelfPlayRunner.run_game()` would create the buffer once and reuse it across moves.

### Complexity
Low. This is a localised change with no impact on the overall structure. The main consideration is ensuring the buffer is not modified after being passed to the network (since the network may hold a reference to it), which can be handled by calling `.clone()` before storing tensors in the experience list — or by storing the move and reward only and re-encoding states during training.

---

## 5. Reduce `GAMES_PER_ITERATION`

**Impact: Medium — halving it halves iteration time**

### The problem
128 games per iteration is a reasonable default, but with `CELL_BUDGET=80` each game is 4× longer than with `CELL_BUDGET=20`. The total number of experience tuples per iteration is now:

```
128 games × 160 moves = 20,480 tuples
```

This may be more data than is needed for a stable gradient update, especially with advantage normalisation already reducing variance.

### The fix
Reduce `GAMES_PER_ITERATION` in `trainer.py`:

```python
GAMES_PER_ITERATION = 64  # down from 128
```

### Files that would change
- **`trainer.py`** — One constant change.

### Trade-off
Fewer games means noisier gradient estimates. With advantage normalisation in place this is partially mitigated. Worth trying as a quick experiment before investing in the more complex improvements above — if training stability is acceptable at 64 games, the 2× speedup is essentially free.

---

## Summary

| # | Change | Files | Complexity | Impact |
|---|--------|-------|------------|--------|
| 1 | Batch forward passes | `self_play.py` | Moderate | High |
| 2 | Multiprocess self-play | `self_play.py`, `trainer.py` | High | Medium |
| 3 | Vectorise Conway simulation | `grid.py`, `self_play.py` | Low–Medium | Medium |
| 4 | Pre-allocate tensors | `self_play.py` | Low | Low–Medium |
| 5 | Reduce `GAMES_PER_ITERATION` | `trainer.py` | Trivial | Medium |

**Recommended order:** Start with #5 (free, immediate), then #1 (highest leverage), then #3 (pairs well with #1). Improvements #2 and #4 are worth revisiting if further gains are needed after #1 and #3.
