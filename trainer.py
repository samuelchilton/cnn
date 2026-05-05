#top -pid $(pgrep -f trainer.py)

# Board (must match game spec)
GRID_SIZE = 20
CELL_BUDGET = 20
NUM_GENERATIONS = 128

# Network
CHANNELS = 64
NUM_RES_BLOCKS = 6

# Self-play
GAMES_PER_ITERATION = 128
OPPONENT_POOL_SIZE = 10
TEMPERATURE = 1.0
TEMPERATURE_CUTOFF = 15

# Training
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
#Reduced from initial value of 5. Caused loss function to explode
EPOCHS_PER_ITERATION = 1
MAX_ITERATIONS = 500

# Reward
MARGIN_WEIGHT = 0.01

# Checkpoints
CHECKPOINT_DIR = "checkpoints/"
CHECKPOINT_INTERVAL = 10
METRICS_FILE = "training_metrics.csv"

# Benchmarks
BENCHMARK_INTERVAL = 10
BENCHMARK_GAMES = 50

if TEMPERATURE_CUTOFF >= CELL_BUDGET:
    raise ValueError(
        f"Configuration error: TEMPERATURE_CUTOFF ({TEMPERATURE_CUTOFF}) must be "
        f"less than CELL_BUDGET ({CELL_BUDGET}) or greedy play never triggers."
    )

# stdlib imports — safe at module level (no circular dependency)
import csv
import os
import random

import torch

# Domain imports (network, self_play, etc.) all import constants from this
# module, so they cannot be imported at module level here without creating a
# circular dependency.  They are imported lazily inside the functions below.


def reinforce_update(network, optimizer, batch, baseline):
    """
    One gradient step over a batch of (state_tensor, move, reward) tuples.
    Returns mean loss.
    """
    states  = torch.cat([s for s, m, r in batch], dim=0)          # (B, 3, H, W)
    moves   = torch.tensor([m for s, m, r in batch], dtype=torch.long)    # (B,)
    rewards = torch.tensor([r for s, m, r in batch], dtype=torch.float32) # (B,)

    logits = network(states)  # (B, GRID_SIZE²)

    # Derive occupied mask per sample from input planes 0 and 1
    occupied = (states[:, 0] + states[:, 1]).view(states.shape[0], -1).bool()
    logits = logits.masked_fill(occupied, float('-inf'))

    log_probs      = torch.log_softmax(logits, dim=-1)
    move_log_probs = log_probs.gather(1, moves.unsqueeze(1)).squeeze(1)

    advantages = rewards - baseline
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    loss = -(move_log_probs * advantages).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


def run_benchmark(network, random_agent, checkpoint0_path):
    """
    Evaluate current network with greedy play against two fixed opponents.
    Returns a dict with 'bench_random_wr' and 'bench_checkpoint0_wr' (None if
    checkpoint 0 does not yet exist).
    """
    from network import PolicyNetwork
    from self_play import SelfPlayRunner
    network.eval()
    runner = SelfPlayRunner()

    n_wins = sum(
        int(runner.run_game(network, random_agent, i, greedy=True)[1]['current_won'])
        for i in range(BENCHMARK_GAMES)
    )
    results = {'bench_random_wr': n_wins / BENCHMARK_GAMES, 'bench_checkpoint0_wr': None}

    if checkpoint0_path is not None and os.path.exists(checkpoint0_path):
        ckpt0_net = PolicyNetwork()
        state = torch.load(checkpoint0_path, map_location='cpu', weights_only=False)
        ckpt0_net.load_state_dict(state['model_state_dict'])
        ckpt0_net.eval()
        n_wins = sum(
            int(runner.run_game(network, ckpt0_net, i, greedy=True)[1]['current_won'])
            for i in range(BENCHMARK_GAMES)
        )
        results['bench_checkpoint0_wr'] = n_wins / BENCHMARK_GAMES

    return results


def _log_metrics(iteration, loss, mean_reward, mean_margin, pool_wr, bench=None):
    bench_str = (f' | bench_wr {bench["bench_random_wr"]:.2f}' if bench else '')
    print(
        f'Iter {iteration:3d} | loss {loss:.3f} | reward {mean_reward:+.2f} | '
        f'margin {mean_margin:+.2f} | pool_wr {pool_wr:.2f}{bench_str}'
    )

    write_header = not os.path.exists(METRICS_FILE) or os.path.getsize(METRICS_FILE) == 0
    with open(METRICS_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                'iteration', 'loss', 'mean_reward', 'mean_margin',
                'pool_wr', 'bench_random_wr', 'bench_checkpoint0_wr',
            ])
        bench_random  = f'{bench["bench_random_wr"]:.4f}'      if bench                           else ''
        bench_ckpt0   = f'{bench["bench_checkpoint0_wr"]:.4f}' if bench and bench['bench_checkpoint0_wr'] is not None else ''
        writer.writerow([
            iteration, f'{loss:.4f}', f'{mean_reward:.4f}',
            f'{mean_margin:.4f}', f'{pool_wr:.4f}',
            bench_random, bench_ckpt0,
        ])


def main():
    from network import PolicyNetwork
    from self_play import SelfPlayRunner
    from opponent_pool import OpponentPool, RandomAgent
    from checkpoint import save_checkpoint, load_checkpoint, find_latest_checkpoint
    network   = PolicyNetwork()
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    pool      = OpponentPool()
    runner    = SelfPlayRunner()
    random_agent   = RandomAgent()
    baseline       = 0.0
    start_iteration = 1
    checkpoint0_path = None

    latest = find_latest_checkpoint(CHECKPOINT_DIR)
    if latest:
        start_iteration = load_checkpoint(latest, network, optimizer, pool)
        print(f'Resuming from {latest}, starting at iteration {start_iteration}')
        ckpt0 = os.path.join(CHECKPOINT_DIR, f'checkpoint_{CHECKPOINT_INTERVAL:04d}.pt')
        if os.path.exists(ckpt0):
            checkpoint0_path = ckpt0

    for iteration in range(start_iteration, MAX_ITERATIONS + 1):
        # --- Self-play ---
        network.eval()
        experiences, stats = runner.run_games(network, pool, GAMES_PER_ITERATION)
        pool_wr     = stats['n_wins'] / GAMES_PER_ITERATION
        mean_margin = stats['mean_margin']

        # --- REINFORCE update ---
        network.train()
        random.shuffle(experiences)
        all_losses = []
        for _ in range(EPOCHS_PER_ITERATION):
            for start in range(0, len(experiences), BATCH_SIZE):
                batch = experiences[start : start + BATCH_SIZE]
                if batch:
                    all_losses.append(reinforce_update(network, optimizer, batch, baseline))

        mean_loss   = sum(all_losses) / len(all_losses) if all_losses else 0.0
        mean_reward = sum(r for _, _, r in experiences) / len(experiences)
        baseline    = 0.99 * baseline + 0.01 * mean_reward

        # --- Benchmark evaluation ---
        bench = None
        if iteration % BENCHMARK_INTERVAL == 0:
            bench = run_benchmark(network, random_agent, checkpoint0_path)
            network.train()

        # --- Checkpoint ---
        if iteration % CHECKPOINT_INTERVAL == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f'checkpoint_{iteration:04d}.pt')
            save_checkpoint(ckpt_path, iteration, network, optimizer, pool, baseline)
            pool.add(ckpt_path)
            if checkpoint0_path is None:
                checkpoint0_path = ckpt_path

        # --- Metrics ---
        _log_metrics(iteration, mean_loss, mean_reward, mean_margin, pool_wr, bench)


if __name__ == '__main__':
    main()
