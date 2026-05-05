import random

import torch

from network import PolicyNetwork
from trainer import GRID_SIZE, OPPONENT_POOL_SIZE


class RandomAgent:
    """Uniform-random policy with the same call interface as PolicyNetwork."""

    def __call__(self, x):
        with torch.no_grad():
            return torch.rand(x.shape[0], GRID_SIZE * GRID_SIZE)


class OpponentPool:
    def __init__(self):
        self._entries = [("random", RandomAgent())]  # (path_or_sentinel, network)

    def sample(self):
        """Return a uniformly random network from the pool."""
        _, network = random.choice(self._entries)
        return network

    def add(self, checkpoint_path):
        """Load checkpoint into an eval-mode PolicyNetwork and append to pool.
        If at capacity, the oldest entry is dropped first."""
        if len(self._entries) >= OPPONENT_POOL_SIZE:
            self._entries.pop(0)
        net = PolicyNetwork()
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model_state_dict"])
        net.eval()
        self._entries.append((checkpoint_path, net))

    def get_paths(self):
        """Return checkpoint paths in pool order; RandomAgent is represented as 'random'."""
        return [path for path, _ in self._entries]

    def load_from_paths(self, paths):
        """Restore pool from a saved path list (inverse of get_paths)."""
        self._entries = []
        for path in paths:
            if path == "random":
                self._entries.append(("random", RandomAgent()))
            else:
                net = PolicyNetwork()
                state = torch.load(path, map_location="cpu", weights_only=True)
                net.load_state_dict(state["model_state_dict"])
                net.eval()
                self._entries.append((path, net))
