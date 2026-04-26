# Conway's Game of Life — Self-Play Policy Network

## Overview

A PyTorch implementation of a self-play policy network that learns to play the two-player competitive Conway's Game of Life defined in `spec.md`. Two instances of the same network play each other, alternating cell placements on a shared board. After `NUM_GENERATIONS` simulation steps the network is trained using the outcome — win/loss combined with score margin. Training is resumable via checkpoints.

---

## Goals

- Implement a CNN-based policy network that takes board state as input and outputs a placement decision
- Run self-play games entirely in Python with no human input
- Train the network using REINFORCE (policy gradient) with a win/loss + margin reward signal
- Maintain a pool of past network versions to play against for training stability
- Save checkpoints periodically so training can be resumed
- Log training metrics to a file for later analysis

---

## Tech Stack

- **Python 3**
- **PyTorch** for the network and training loop
- **numpy** for board operations (reuse `grid.py` from the game)
- **csv** (stdlib) for metrics logging

---

## Configuration Constants

All tuneable parameters defined as named constants. The grid constants must match those in the game (`spec.md`).

```python
# Board (must match game spec)
GRID_SIZE = 20
CELL_BUDGET = 20
NUM_GENERATIONS = 128

# Network
CHANNELS = 64               # convolutional filter count
NUM_RES_BLOCKS = 6          # depth of residual tower

# Self-play
GAMES_PER_ITERATION = 128   # self-play games per training iteration
OPPONENT_POOL_SIZE = 10     # how many past checkpoints to keep as opponents
TEMPERATURE = 1.0               # softmax temperature for move sampling (higher = more exploration)
TEMPERATURE_CUTOFF = 15         # per-player move number after which temperature drops to near-zero (greedy). Each player has their own counter; once a player has made TEMPERATURE_CUTOFF moves their remaining moves are greedy. Must be < CELL_BUDGET or it never triggers.

# Training
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS_PER_ITERATION = 5    # gradient steps over self-play data per iteration
MAX_ITERATIONS = 500        # total training iterations before stopping

# Reward
MARGIN_WEIGHT = 0.01        # scalar to weight score margin relative to win/loss signal

# Checkpoints
CHECKPOINT_DIR = "checkpoints/"
CHECKPOINT_INTERVAL = 10    # save a checkpoint every N iterations
METRICS_FILE = "training_metrics.csv"
```

---

## Network Architecture

The network takes the current board state and outputs a policy (where to place next). It uses a CNN with a residual tower, following the AlphaZero-style design.

### Input

A tensor of shape `(batch, 3, GRID_SIZE, GRID_SIZE)` with three planes:

- **Plane 0**: current player's cells (1 where alive, 0 elsewhere)
- **Plane 1**: opponent's cells (1 where alive, 0 elsewhere)
- **Plane 2**: turn indicator — all 1s if this player is the first mover this game, all 0s otherwise

The board is always represented from the perspective of the player whose turn it is — green and red are remapped to "current player" and "opponent" before being fed to the network. This means a single network can play as either colour.

### Architecture

```
Input (3 x GRID_SIZE x GRID_SIZE)
    │
    ▼
Conv2d(3 → CHANNELS, kernel=3, padding=1) + BatchNorm + ReLU
    │
    ▼
Residual Tower: NUM_RES_BLOCKS × ResBlock
    each ResBlock:
        Conv2d(CHANNELS → CHANNELS, kernel=3, padding=1) + BatchNorm + ReLU
        Conv2d(CHANNELS → CHANNELS, kernel=3, padding=1) + BatchNorm
        + skip connection
        ReLU
    │
    ▼
Policy Head:
    Conv2d(CHANNELS → 2, kernel=1) + BatchNorm + ReLU
    Flatten → Linear(2 * GRID_SIZE² → GRID_SIZE²)
    → logits over all GRID_SIZE² cells
```

No value head at this stage — the network is a pure policy network trained with REINFORCE.

### Output

Raw logits of shape `(batch, GRID_SIZE²)`. During play, illegal moves (occupied cells) are masked to `-inf` before applying softmax, so the network never samples an occupied cell.

---

## File Structure

```
/
├── network.py          # PolicyNetwork class (PyTorch nn.Module)
├── trainer.py          # training loop, REINFORCE update, metrics logging
├── self_play.py        # SelfPlayRunner: runs games, collects experience
├── opponent_pool.py    # OpponentPool: manages past network checkpoints
├── checkpoint.py       # save/load checkpoint logic
├── plot_metrics.py     # reads training_metrics.csv and plots training curves (stub)
├── tests_network.py    # test cases (see Test Cases section)
├── checkpoints/        # saved model checkpoints
└── training_metrics.csv
```

The game files (`grid.py`, `main.py`, `data_logger.py`) are reused as-is from the game spec. `self_play.py` imports `Grid` directly from `grid.py`.

---

## Self-Play Runner

`self_play.py` runs complete games between the current network and a randomly sampled opponent from the opponent pool. It collects the data needed to compute the training signal.

### Game Loop

For each self-play game:

1. Instantiate a fresh `Grid`
2. Alternate which network instance is first mover across games (game 0 → current network moves first, game 1 → opponent moves first, and so on)
3. Alternate turns for `CELL_BUDGET * 2` total placements:
   - Build the input tensor from the current board state (from current player's perspective)
   - Forward pass through the current network to get logits
   - Mask occupied cells
   - Sample a move using softmax with `TEMPERATURE` (or near-zero temperature once this player has made `TEMPERATURE_CUTOFF` moves — each player tracks their own count)
   - Place the cell on the board
   - Record `(board_state, move, player)` for each step
4. Run `grid.step()` for `NUM_GENERATIONS` generations
5. Compute scores and winner using `TIE_WINNER` rule
6. Compute reward for each player (see Reward section)
7. Return the full game trajectory

### Experience Format

Each game produces a list of `(state, move, reward)` tuples — one per placement — where `reward` is the final game reward assigned to the player who made that move. These are batched across games for the training update.

---

## Reward Signal

Reward is computed once per game at the end and assigned to all moves made by that player.

```python
margin = (own_score - opponent_score) / (GRID_SIZE * GRID_SIZE)  # normalised to [-1, 1]

if won:
    reward = 1.0 + MARGIN_WEIGHT * margin
elif lost:
    reward = -1.0 + MARGIN_WEIGHT * margin

# Ties never occur — TIE_WINNER always declares a winner, so no tie branch is needed.
```

The margin is normalised by total board cells so it stays in a consistent range regardless of `GRID_SIZE`. `MARGIN_WEIGHT` keeps the win/loss signal dominant while giving the network a gradient signal to maximise score difference, not just win.

---

## Training Loop

`trainer.py` runs the outer training loop. Each iteration:

1. **Self-play**: run `GAMES_PER_ITERATION` games using the current network vs opponents sampled from the pool. Collect all `(state, move, reward)` tuples.
2. **REINFORCE update**: for `EPOCHS_PER_ITERATION` passes over the collected data in batches of `BATCH_SIZE`:
   - Forward pass: get logits for each state
   - Mask illegal moves
   - Compute log-probability of the move that was taken
   - Loss: `−mean(log_prob * reward)` (policy gradient)
   - Backpropagate and update with Adam optimiser
3. **Checkpoint**: every `CHECKPOINT_INTERVAL` iterations, save the current network to `CHECKPOINT_DIR` and add it to the opponent pool
4. **Metrics**: log iteration number, mean reward, mean margin, win rate vs pool, and loss to `METRICS_FILE`
5. Repeat until `MAX_ITERATIONS`

### Baseline

Subtract a baseline from the reward before computing the loss to reduce variance. Use a simple running mean of recent rewards as the baseline:

```python
loss = -mean(log_prob * (reward - baseline))
```

---

## Opponent Pool

`opponent_pool.py` maintains a fixed-size pool of past network checkpoints. The current network is never in the pool — it only enters after a checkpoint is saved.

- Pool is initialised with a randomly-playing agent (uniform distribution over legal moves) so training can start before any checkpoints exist. The random agent occupies one of the `OPPONENT_POOL_SIZE` slots and is rotated out like any other entry when the pool is full.
- When a new checkpoint is added and the pool is full, the oldest entry is removed
- During self-play, the opponent for each game is sampled uniformly at random from the pool
- Pool state (list of checkpoint paths) is saved and restored with each checkpoint so training resumes correctly

### Loading and Running Past Opponents

- When a checkpoint is added to the pool, the network weights are loaded into a `PolicyNetwork` instance immediately and kept in memory for the lifetime of that training iteration
- Past opponent networks are always run in inference mode — `model.eval()` and wrapped in `torch.no_grad()` — they never accumulate gradients
- `OpponentPool.sample()` returns a ready-to-use `PolicyNetwork` instance, not a file path — the caller does not need to know anything about checkpoints or disk I/O
- All `OPPONENT_POOL_SIZE` networks are held in memory simultaneously. On a 20x20 board with `CHANNELS = 64` and `NUM_RES_BLOCKS = 6` the network is small enough that this is not a memory concern
- The random agent is implemented as a lightweight object with the same interface as `PolicyNetwork` (i.e. it accepts a board state tensor and returns logits) so the self-play runner does not need to special-case it

---

## Checkpointing

`checkpoint.py` handles saving and loading. A checkpoint contains:

```python
{
    'iteration': int,
    'model_state_dict': network.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'opponent_pool': list of checkpoint file paths,
    'baseline': float,
    'config': dict of all constants
}
```

On startup, `trainer.py` checks for the latest checkpoint in `CHECKPOINT_DIR`. If one exists it loads it and resumes from that iteration. If the saved config does not match the current constants, raise a `ValueError` explaining which constants have changed — do not silently train with mismatched config.

---

## Test Cases

All tests live in `tests_network.py` using `unittest`. Run with `python tests_network.py`.

### Network

- **Output shape**: assert forward pass on a batch of size 4 produces logits of shape `(4, GRID_SIZE²)`.
- **Illegal move masking**: place some cells on the board, assert that after masking the logits for occupied cells are `-inf` and softmax assigns them zero probability.
- **Perspective remapping**: construct a board with green cells, assert that feeding it as green's turn vs red's turn produces different plane 0 / plane 1 inputs.
- **No NaNs**: run a forward pass with random input, assert no NaN values in output.

### Self-Play Runner

- **Game length**: run one self-play game, assert the trajectory contains exactly `CELL_BUDGET * 2` steps.
- **No illegal moves**: run 10 self-play games, assert no two placements in any game share the same cell index.
- **Reward assignment**: run a game, assert every move by the winner has a positive reward and every move by the loser has a negative reward.
- **First-mover alternation**: run two games, assert game 0 has the current network as first mover and game 1 has the opponent as first mover.

### Reward

- **Win reward > loss reward**: assert that a winning reward is always greater than a losing reward for any margin value.
- **Margin normalisation**: assert reward values stay within `[-1 - MARGIN_WEIGHT, 1 + MARGIN_WEIGHT]`.

### Training

- **Loss decreases**: run 3 training iterations on a small number of self-play games, assert mean loss on iteration 3 is lower than iteration 1.
- **Gradient flow**: after one backward pass, assert that all network parameters have non-None gradients.

### Checkpointing

- **Save and load**: save a checkpoint, load it into a fresh network, assert the weights are identical.
- **Config mismatch**: save a checkpoint with `GRID_SIZE = 20`, attempt to load it with `GRID_SIZE = 15`, assert a `ValueError` is raised.
- **Resume iteration**: save a checkpoint at iteration 5, reload and assert training resumes from iteration 6 not iteration 1.
- **Opponent pool persistence**: save a checkpoint with 3 pool entries, reload and assert the pool contains the same 3 entries.

---

## Visualisation and Diagnostics

### 1. Terminal Metrics During Training

During each training iteration the following are printed to the terminal and appended to `METRICS_FILE`:

- Current iteration number
- Mean reward across all self-play games this iteration
- Mean score margin (green score − red score, normalised)
- Win rate against the opponent pool
- Mean policy gradient loss
- Win rate against fixed benchmarks (see below)

Format should be a single compact line per iteration, e.g:
```
Iter  42 | loss 0.847 | reward +0.21 | margin +0.08 | pool_wr 0.61 | bench_wr 0.84
```

### 2. Metrics Plot Script

A standalone script `plot_metrics.py` reads `training_metrics.csv` and produces a single figure with four subplots:

- Loss over iterations
- Mean reward over iterations
- Win rate vs opponent pool over iterations
- Win rate vs fixed benchmarks over iterations

The script can be run at any time during or after training:
```
python plot_metrics.py
```

Uses `matplotlib`. The plot is saved to `training_metrics.png` and also displayed interactively. No other dependencies required.

### 3. Fixed Benchmark Evaluation

Every `BENCHMARK_INTERVAL = 10` iterations, the current network plays `BENCHMARK_GAMES = 50` games each against two fixed opponents:

- **Random agent**: the uniform random player from the opponent pool initialisation
- **Checkpoint 0**: the very first saved checkpoint from iteration `CHECKPOINT_INTERVAL`

These win rates are logged separately in `training_metrics.csv` as `bench_random_wr` and `bench_checkpoint0_wr`. Unlike pool win rate (which rises with the pool), these are absolute measures — a network that beats the random agent 95% of the time at iteration 200 is objectively stronger than one that beats it 60% of the time at iteration 50, regardless of what the pool win rate looks like.

On iterations where benchmark eval does not run, `bench_random_wr` and `bench_checkpoint0_wr` are left blank in the CSV row. `bench_checkpoint0_wr` is also left blank on any benchmark iteration where checkpoint 0 does not yet exist (i.e. before iteration `CHECKPOINT_INTERVAL` has been reached).

Benchmark games are run with greedy move selection (temperature → 0) so results reflect the network's best play rather than its exploratory behaviour.

Add the following constants to the configuration:

```python
BENCHMARK_INTERVAL = 10     # run fixed benchmark eval every N iterations
BENCHMARK_GAMES = 50        # games per benchmark opponent
```

---

## Future Enhancements

### Board Visualisation
At regular intervals during training, print the network's top-N preferred moves on a blank board as ASCII, with move preference indicated by rank (1 = most preferred). If early in training moves are scattered randomly and later they cluster into known Conway patterns (2x2 blocks, lines of 3), this confirms the network is learning spatial structure rather than memorising positions.

### Game Replays
Save a sample of complete self-play games from each checkpoint — move sequences and final board states — to a replay log file. A separate `replay.py` script renders them in the terminal step by step, showing the placement phase and final board. Watching how placement strategies evolve across checkpoints is the most intuitive way to confirm the network is genuinely improving.

---



### 1. Sparse and delayed reward signal
Every move a player makes gets the same reward assigned at the end of the game — move 1 and move 20 both get +1 if you won. REINFORCE with this kind of uniform delayed reward is noisy and slow to converge. Training may appear to stall for a long time before clicking. The eventual fix is adding a value head (Actor-Critic), which gives a per-move signal. See Open Questions.

### 2. Random agent baseline is too easy and too brief
The network will beat the random agent quickly. If the pool fills up entirely with early weak checkpoints the network is effectively still playing weak opponents for too long. Consider keeping the random agent as a permanent pool member that never gets rotated out, to maintain a diversity floor throughout training.

### 3. Reward collapse / degenerate strategies
Self-play can produce co-evolved degenerate strategies — both networks converge on a narrow approach that beats the current opponent but is brittle against anything novel. Win rate alone won't reveal this. Periodically evaluate the current network against the random agent and very early checkpoints to confirm it still beats them convincingly.

### 4. Input representation missing remaining budget
The network sees who has cells where and who moved first, but not how many cells each player has left to place. Early in placement this is strategically significant. Consider a fourth input plane encoding remaining budget, or a scalar appended after the convolutional tower.

### 5. Limited receptive field
With `NUM_RES_BLOCKS = 6` and kernel size 3, the theoretical receptive field is 13x13 — barely covering the full 20x20 board at the deepest layer. The effective receptive field is smaller. The network may struggle to reason about interactions between patterns on opposite sides of the board.

### 6. Temperature cutoff bug
`TEMPERATURE_CUTOFF` must be strictly less than `CELL_BUDGET` or it never triggers — each player only makes `CELL_BUDGET` moves total. The constant is set to 15 (< 20) so the last 5 moves of each player are greedy. If this is ever changed, ensure it remains below `CELL_BUDGET`. A startup assertion should enforce this.

### 7. No interpretability hooks
The training loop has no visibility into what the network is actually learning. It may be memorising lucky opening positions rather than learning genuine Conway patterns. A useful diagnostic is to periodically print the network's top-3 preferred moves on a blank board — if they cluster in one region rather than spreading across the board, the network may be overfitting to a narrow opening strategy.

### 8. GAMES_PER_ITERATION may be too low
128 games × 20 moves = 2560 training tuples per iteration. With a noisy reward signal this may not be enough for stable gradient updates. If training is unstable or slow to improve, increase `GAMES_PER_ITERATION` before adjusting learning rate or architecture.

---



- **Value head / Actor-Critic**: starting with pure REINFORCE (no value head). REINFORCE is simpler and sufficient to confirm the network is learning. Once win rate against the random agent is clearly climbing, consider adding a value head as a second output branch on the residual tower — this enables Actor-Critic training, which reduces gradient noise and should converge faster. The residual tower architecture is already compatible with this upgrade and would not need to be restructured.
- **Tree search**: AlphaZero uses Monte Carlo Tree Search at inference time to improve move quality. Not implemented here — the network plays greedily after `TEMPERATURE_CUTOFF`. Could be added later.
- **Reward shaping**: the current reward is assigned uniformly to all moves in a game. A finer-grained signal (e.g. discounted rewards, or move-level credit assignment) might train faster but is significantly more complex.
- **Evaluation protocol**: win rate vs the opponent pool is a noisy signal. A cleaner eval would be a round-robin tournament between the current network and several fixed past checkpoints, run periodically.
