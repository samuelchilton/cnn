import os
import re

import torch

from trainer import (
    GRID_SIZE, CELL_BUDGET, NUM_GENERATIONS,
    CHANNELS, NUM_RES_BLOCKS,
)


def _current_config():
    return {
        'GRID_SIZE': GRID_SIZE,
        'CELL_BUDGET': CELL_BUDGET,
        'NUM_GENERATIONS': NUM_GENERATIONS,
        'CHANNELS': CHANNELS,
        'NUM_RES_BLOCKS': NUM_RES_BLOCKS,
    }


def save_checkpoint(path, iteration, network, optimizer, opponent_pool, baseline):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save({
        'iteration': iteration,
        'model_state_dict': network.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'opponent_pool': opponent_pool.get_paths(),
        'baseline': baseline,
        'config': _current_config(),
    }, path)


def load_checkpoint(path, network, optimizer, opponent_pool):
    state = torch.load(path, map_location='cpu', weights_only=False)

    saved_config = state['config']
    current_config = _current_config()
    mismatched = [
        k for k in current_config if current_config[k] != saved_config.get(k)
    ]
    if mismatched:
        details = ', '.join(
            f'{k}: saved={saved_config.get(k)}, current={current_config[k]}'
            for k in mismatched
        )
        raise ValueError(f'Checkpoint config mismatch — {details}')

    network.load_state_dict(state['model_state_dict'])
    optimizer.load_state_dict(state['optimizer_state_dict'])
    opponent_pool.load_from_paths(state['opponent_pool'])
    return state['iteration'] + 1


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None

    pattern = re.compile(r'^checkpoint_(\d+)\.pt$')
    best_iter = -1
    best_path = None

    for fname in os.listdir(checkpoint_dir):
        m = pattern.match(fname)
        if m:
            iteration = int(m.group(1))
            if iteration > best_iter:
                best_iter = iteration
                best_path = os.path.join(checkpoint_dir, fname)

    return best_path
