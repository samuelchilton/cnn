# Implementation Plan — Self-Play Policy Network

Each step is self-contained and testable before moving on to the next. Steps reference the relevant section of `spec_network.md`.

---

## ~~Step 1 — `trainer.py`: Constants and startup validation~~ ✅ DONE

**Spec ref:** *Configuration Constants*, *Checkpointing* (config mismatch validation)

Define all named constants at the top of `trainer.py`. This is the entry point for training and the single source of truth for configuration:

```
GRID_SIZE, CELL_BUDGET, NUM_GENERATIONS
CHANNELS, NUM_RES_BLOCKS
GAMES_PER_ITERATION, OPPONENT_POOL_SIZE, TEMPERATURE, TEMPERATURE_CUTOFF
LEARNING_RATE, BATCH_SIZE, EPOCHS_PER_ITERATION, MAX_ITERATIONS
MARGIN_WEIGHT
CHECKPOINT_DIR, CHECKPOINT_INTERVAL, METRICS_FILE
BENCHMARK_INTERVAL, BENCHMARK_GAMES
```

Also add a startup assertion that enforces `TEMPERATURE_CUTOFF < CELL_BUDGET` (noted as a known issue in the spec). The rest of `trainer.py` is a stub at this stage — just `if __name__ == '__main__': pass`.

**Verification:** `python3 trainer.py` runs without error. ✅

---

## ~~Step 2 — `network.py`: `ResBlock` and `PolicyNetwork`~~ ✅ DONE

**Spec ref:** *Network Architecture*

Implement two classes:

### 2a. `ResBlock`

A single residual block:
- Conv2d(CHANNELS → CHANNELS, kernel=3, padding=1) + BatchNorm2d + ReLU
- Conv2d(CHANNELS → CHANNELS, kernel=3, padding=1) + BatchNorm2d
- Add skip connection (input + output of above)
- Final ReLU

### 2b. `PolicyNetwork(nn.Module)`

Full architecture as specified:

1. **Input stem:** Conv2d(3 → CHANNELS, kernel=3, padding=1) + BatchNorm2d + ReLU
2. **Residual tower:** `NUM_RES_BLOCKS` sequential `ResBlock` instances
3. **Policy head:**
   - Conv2d(CHANNELS → 2, kernel=1) + BatchNorm2d + ReLU
   - Flatten
   - Linear(2 × GRID_SIZE² → GRID_SIZE²)
   - Output: raw logits of shape `(batch, GRID_SIZE²)`

### 2c. `mask_logits(logits, grid)` helper function

Takes a logits tensor `(batch, GRID_SIZE²)` and a `Grid` instance (or a boolean mask of occupied cells). Sets logits for occupied cells to `-inf`. This function lives in `network.py` and is used by both `self_play.py` and the training loop.

The perspective remapping (whose cells are in plane 0 vs plane 1) is handled in `self_play.py` in the next step — `network.py` is agnostic to colour.

**Verification:** Instantiate the network, run a forward pass on a random `(4, 3, 20, 20)` tensor, assert output shape is `(4, 400)` and contains no NaNs. ✅

---

## ~~Step 3 — `self_play.py`: Board encoding helpers~~ ✅ DONE

**Spec ref:** *Network Architecture — Input*, *Self-Play Runner — Game Loop*

Before building the full game runner, implement the stateless helper functions that `self_play.py` will use:

### 3a. `board_to_tensor(grid, current_colour, first_mover_colour) → torch.Tensor`

Returns a `(1, 3, GRID_SIZE, GRID_SIZE)` float tensor:
- **Plane 0:** cells belonging to `current_colour`
- **Plane 1:** cells belonging to the opponent
- **Plane 2:** all 1s if `current_colour == first_mover_colour`, else all 0s

This is the perspective remapping described in the spec — the network always sees its own cells in plane 0 regardless of whether it is green or red.

### 3b. `select_move(network, tensor, grid, player_move_count) → int`

Given a network, an input tensor, the current grid, and how many moves this player has already made:
- Forward pass → logits `(1, GRID_SIZE²)`
- Mask occupied cells via `mask_logits`
- If `player_move_count < TEMPERATURE_CUTOFF`: sample from softmax with `TEMPERATURE`
- Else: argmax (greedy)
- Return flat cell index

**Verification:** Call `board_to_tensor` on an empty grid as green/red; assert plane shapes and that plane 2 flips correctly. Call `select_move` and assert the returned index corresponds to an empty cell. ✅

---

## ~~Step 4 — `self_play.py`: `SelfPlayRunner`~~ ✅ DONE

**Spec ref:** *Self-Play Runner — Game Loop*, *Self-Play Runner — Experience Format*, *Reward Signal*

### 4a. `compute_reward(own_score, opponent_score, won) → float`

Implement the reward formula from the spec:
```
margin = (own_score - opponent_score) / (GRID_SIZE * GRID_SIZE)
reward = (1.0 if won else -1.0) + MARGIN_WEIGHT * margin
```

### 4b. `SelfPlayRunner.run_game(current_network, opponent_network, game_index) → list`

Runs one complete game and returns a trajectory — a list of `(state_tensor, move, reward, player)` tuples, one per placement.

Steps:
1. Instantiate a fresh `Grid`
2. Determine first mover by `game_index % 2` (even → current network moves first)
3. Track per-player move counts (for `TEMPERATURE_CUTOFF`)
4. Alternate turns for `CELL_BUDGET * 2` total placements:
   - Call `board_to_tensor` from the current player's perspective
   - Call `select_move` (using current network if it's their turn, opponent network otherwise)
   - Place the cell on the grid
   - Record `(state_tensor, move_index, player_id)` — reward is filled in after the game
5. Run `grid.step()` for `NUM_GENERATIONS` generations
6. Compute scores via `grid.count_alive`; determine winner using same `TIE_WINNER` rule as `main.py`
7. Compute reward for each player via `compute_reward`
8. Fill in the reward field for each recorded step based on which player made that move
9. Return the completed trajectory

### 4c. `SelfPlayRunner.run_games(current_network, opponent_pool, n) → list`

Runs `n` games, sampling a fresh opponent from the pool for each game, and returns the concatenated list of all `(state_tensor, move, reward)` tuples.

Opponent networks are always run with `model.eval()` and `torch.no_grad()`.

**Verification:** Run one game, assert trajectory length is exactly `CELL_BUDGET * 2`. Run 10 games and assert no two placements in any single game share a cell index (no illegal moves).

---

## ~~Step 5 — `opponent_pool.py`: `RandomAgent` and `OpponentPool`~~ ✅ DONE

**Spec ref:** *Opponent Pool*, *Opponent Pool — Loading and Running Past Opponents*

### 5a. `RandomAgent`

A lightweight class with the same interface as `PolicyNetwork`:
- Accepts a board state tensor and returns logits (uniform random values, same shape as `PolicyNetwork` output)
- Always run in inference mode — no gradients

The self-play runner does not need to special-case this; it calls the same interface as any other network.

### 5b. `OpponentPool`

- `__init__()`: initialise pool with one `RandomAgent` (counts as one of the `OPPONENT_POOL_SIZE` slots)
- `sample() → nn.Module`: return a uniformly random entry from the pool
- `add(checkpoint_path)`: load the checkpoint into a `PolicyNetwork` instance set to `eval()` + `no_grad()`, append to pool; if pool is at capacity, remove the oldest entry first
- `get_paths() → list`: return the list of checkpoint file paths currently in the pool (used for checkpoint persistence; the random agent is represented as the sentinel string `"random"`)
- `load_from_paths(paths)`: restore the pool from a saved list of paths, re-instantiating each `PolicyNetwork` from disk and re-adding the `RandomAgent` for `"random"` entries

All `OPPONENT_POOL_SIZE` networks are held in memory simultaneously.

**Verification:** Instantiate pool, assert `sample()` returns the random agent. Add a dummy checkpoint, assert pool size does not exceed `OPPONENT_POOL_SIZE` after repeated additions.

---

## ~~Step 6 — `checkpoint.py`: Save and load~~ ✅ DONE

**Spec ref:** *Checkpointing*

### 6a. `save_checkpoint(path, iteration, network, optimizer, opponent_pool, baseline)`

Saves a dict to disk via `torch.save`:
```python
{
    'iteration': iteration,
    'model_state_dict': network.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'opponent_pool': opponent_pool.get_paths(),
    'baseline': baseline,
    'config': {
        'GRID_SIZE': GRID_SIZE, 'CELL_BUDGET': CELL_BUDGET,
        'NUM_GENERATIONS': NUM_GENERATIONS, 'CHANNELS': CHANNELS,
        'NUM_RES_BLOCKS': NUM_RES_BLOCKS,
    }
}
```

Creates `CHECKPOINT_DIR` if it does not exist.

### 6b. `load_checkpoint(path, network, optimizer, opponent_pool) → int`

Loads the checkpoint and:
1. Compares the saved `config` dict against current constants — if any key differs, raises a `ValueError` naming the mismatched keys
2. Calls `network.load_state_dict`, `optimizer.load_state_dict`
3. Calls `opponent_pool.load_from_paths` to restore the pool
4. Returns `saved_iteration + 1` (the next iteration to run)

### 6c. `find_latest_checkpoint(checkpoint_dir) → str | None`

Scans `checkpoint_dir` for checkpoint files (e.g. `checkpoint_0010.pt`) and returns the path of the one with the highest iteration number, or `None` if the directory is empty or does not exist.

**Verification:** Save a checkpoint, load it into a fresh network, assert `state_dict` values are identical. Save with `GRID_SIZE=20`, attempt load with `GRID_SIZE=15`, assert `ValueError`.

---

## ~~Step 7 — `trainer.py`: Training loop~~ ✅ DONE

**Spec ref:** *Training Loop*, *Training Loop — Baseline*, *Visualisation and Diagnostics — Terminal Metrics*, *Visualisation and Diagnostics — Fixed Benchmark Evaluation*

Fill out `trainer.py` with the full training loop. The constants from Step 1 are already at the top.

### 7a. REINFORCE update function

```
def reinforce_update(network, optimizer, batch, baseline):
```

For a batch of `(state_tensor, move, reward)` tuples:
1. Stack state tensors into a batch
2. Forward pass → logits; mask illegal moves
3. Compute log-probability of the recorded move via `log_softmax`
4. Loss: `−mean(log_prob × (reward − baseline))`
5. Backpropagate and step the optimizer
6. Return the mean loss value

### 7b. Baseline tracking

Maintain a running mean of recent rewards as the baseline scalar. Update it after each REINFORCE update using a simple exponential moving average or cumulative mean.

### 7c. Benchmark evaluation function

```
def run_benchmark(network, random_agent, checkpoint0_path) -> dict
```

Runs `BENCHMARK_GAMES` games against the random agent and (if `checkpoint0_path` is not `None`) `BENCHMARK_GAMES` games against checkpoint 0, using greedy move selection (temperature → 0). Returns a dict of win rates.

### 7d. Metrics logging

Open `METRICS_FILE` in append mode. On the first iteration (or if the file does not exist), write the CSV header:
```
iteration, loss, mean_reward, mean_margin, pool_wr, bench_random_wr, bench_checkpoint0_wr
```

After each iteration, write one row. Leave `bench_random_wr` and `bench_checkpoint0_wr` blank on non-benchmark iterations.

Also print a compact terminal line each iteration:
```
Iter  42 | loss 0.847 | reward +0.21 | margin +0.08 | pool_wr 0.61 | bench_wr 0.84
```

### 7e. Main training loop

```python
def main():
```

1. Validate constants (Step 1 assertion)
2. Instantiate `PolicyNetwork`, Adam optimizer, `OpponentPool`
3. Check for the latest checkpoint via `find_latest_checkpoint`; if found, call `load_checkpoint` and resume from the returned iteration number
4. For each iteration from `start_iteration` to `MAX_ITERATIONS`:
   a. Self-play: `runner.run_games(network, pool, GAMES_PER_ITERATION)`
   b. REINFORCE update for `EPOCHS_PER_ITERATION` passes over the data in batches
   c. Run benchmark eval if `iteration % BENCHMARK_INTERVAL == 0`
   d. Save checkpoint if `iteration % CHECKPOINT_INTERVAL == 0`; add to pool via `pool.add`
   e. Log metrics to terminal and CSV

**Verification:** Run 1–2 iterations with `GAMES_PER_ITERATION = 4` and `BATCH_SIZE = 4` to confirm no runtime errors and that the metrics CSV is written correctly.

---

## ~~Step 8 — `plot_metrics.py`: Stub~~ ✅ DONE

**Spec ref:** *Visualisation and Diagnostics — Metrics Plot Script*

Create the file with a TODO comment:

```python
# TODO: implement plot_metrics.py
# Reads training_metrics.csv and plots four subplots:
#   - Loss over iterations
#   - Mean reward over iterations
#   - Win rate vs opponent pool over iterations
#   - Win rate vs fixed benchmarks over iterations
# Saves output to training_metrics.png and displays interactively.
# Requires matplotlib.
```

---

## ~~Step 9 — `tests_network.py`: Full test suite~~ ✅ DONE

**Spec ref:** *Test Cases*

Implement all tests using `unittest`. Group into four test classes matching the spec:

### `TestNetwork`
- **Output shape**: batch of 4 → logits shape `(4, GRID_SIZE²)`
- **Illegal move masking**: assert masked cells have `-inf` logits and zero softmax probability
- **Perspective remapping**: same board fed as green vs red produces different plane 0 / plane 1 values
- **No NaNs**: forward pass on random input produces no NaN values

### `TestSelfPlay`
- **Game length**: one game → trajectory has exactly `CELL_BUDGET * 2` steps
- **No illegal moves**: 10 games, no two placements share a cell index within any game
- **Reward assignment**: winner's moves all have positive reward; loser's moves all have negative reward
- **First-mover alternation**: game 0 → current network is first mover; game 1 → opponent is first mover

### `TestReward`
- **Win reward > loss reward**: for any margin value, winning reward > losing reward
- **Margin normalisation**: reward stays within `[−1 − MARGIN_WEIGHT, 1 + MARGIN_WEIGHT]`

### `TestCheckpointing`
- **Save and load**: save checkpoint, load into fresh network, assert weights identical
- **Config mismatch**: save with `GRID_SIZE=20`, load with `GRID_SIZE=15` → `ValueError`
- **Resume iteration**: save at iteration 5, reload, assert training resumes from iteration 6
- **Opponent pool persistence**: save with 3 pool entries, reload, assert pool contains same 3 entries

### `TestTraining` (may be slow — run separately if needed)
- **Loss decreases**: 3 iterations with small game count, assert loss at iteration 3 < iteration 1
- **Gradient flow**: after one backward pass, all parameters have non-None `.grad`

**Verification:** `python3 tests_network.py -v` — all tests pass.

---

## Implementation Order Summary

| Step | File | Depends on |
|------|------|------------|
| 1 | `trainer.py` (constants + stub) | nothing |
| 2 | `network.py` | Step 1 (constants) |
| 3 | `self_play.py` (helpers) | Step 2 |
| 4 | `self_play.py` (SelfPlayRunner) | Step 3 |
| 5 | `opponent_pool.py` | Step 2 |
| 6 | `checkpoint.py` | Steps 2, 5 |
| 7 | `trainer.py` (full loop) | Steps 4, 5, 6 |
| 8 | `plot_metrics.py` | nothing |
| 9 | `tests_network.py` | Steps 2–7 |
