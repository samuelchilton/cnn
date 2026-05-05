import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import sys
import os

METRICS_FILE = "training_metrics.csv"


def plot(path=METRICS_FILE):
    if not os.path.exists(path):
        print(f"Metrics file not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Coerce numeric columns (bench columns are sparse and may have empty strings)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle("Training Metrics", fontsize=14, fontweight='bold')

    iters = df['iteration']

    # --- Loss ---
    ax = axes[0]
    ax.plot(iters, df['loss'], color='steelblue', linewidth=0.8, label='loss')
    ax.set_ylabel("Loss")
    ax.set_title("Policy Gradient Loss")
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Mean reward ---
    ax = axes[1]
    ax.plot(iters, df['mean_reward'], color='darkorange', linewidth=0.8, label='mean reward')
    ax.set_ylabel("Mean Reward")
    ax.set_title("Mean Reward per Step")
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Pool win rate ---
    ax = axes[2]
    ax.plot(iters, df['pool_wr'], color='seagreen', linewidth=0.8, label='pool win rate')
    ax.axhline(0.5, color='black', linewidth=0.5, linestyle='--', label='random baseline')
    ax.set_ylabel("Win Rate")
    ax.set_title("Win Rate vs Opponent Pool")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Benchmark win rates ---
    ax = axes[3]
    bench_random = df['bench_random_wr'].dropna()
    bench_ckpt0  = df['bench_checkpoint0_wr'].dropna()

    if not bench_random.empty:
        ax.plot(
            df.loc[bench_random.index, 'iteration'], bench_random,
            color='crimson', marker='o', markersize=4, linewidth=0.8,
            label='vs random agent',
        )
    if not bench_ckpt0.empty:
        ax.plot(
            df.loc[bench_ckpt0.index, 'iteration'], bench_ckpt0,
            color='purple', marker='s', markersize=4, linewidth=0.8,
            label='vs checkpoint 0',
        )

    ax.axhline(0.5, color='black', linewidth=0.5, linestyle='--', label='random baseline')
    ax.set_ylabel("Win Rate")
    ax.set_title("Benchmark Win Rates (greedy play, every 10 iterations)")
    ax.set_xlabel("Iteration")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    output_path = "training_metrics.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved to {output_path}")
    plt.show()


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else METRICS_FILE
    plot(path)
