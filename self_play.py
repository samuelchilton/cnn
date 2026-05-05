import numpy as np
import torch

from grid import Grid
from network import mask_logits
from trainer import (
    GRID_SIZE, CELL_BUDGET, NUM_GENERATIONS,
    TEMPERATURE, TEMPERATURE_CUTOFF, MARGIN_WEIGHT,
)


def board_to_tensor(grid, current_colour, first_mover_colour):
    """
    Encode board state from the perspective of current_colour.
    Returns a (1, 3, GRID_SIZE, GRID_SIZE) float tensor.
      Plane 0: current player's cells
      Plane 1: opponent's cells
      Plane 2: all 1s if current_colour is the first mover, else all 0s
    """
    if current_colour == 'green':
        own = grid.green.astype(np.float32)
        opp = grid.red.astype(np.float32)
    else:
        own = grid.red.astype(np.float32)
        opp = grid.green.astype(np.float32)

    turn_plane = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32) \
        if current_colour == first_mover_colour \
        else np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    planes = np.stack([own, opp, turn_plane], axis=0)  # (3, H, W)
    return torch.from_numpy(planes).unsqueeze(0)        # (1, 3, H, W)


def _occupied_mask(grid):
    """Return a flat (GRID_SIZE²,) boolean numpy array — True where occupied."""
    return (grid.green | grid.red).ravel()


def select_move(network, tensor, grid, player_move_count):
    """
    Choose a move index (flat cell index) for the current player.
    Uses temperature sampling until player_move_count >= TEMPERATURE_CUTOFF,
    then switches to greedy argmax.
    """
    with torch.no_grad():
        logits = network(tensor)                        # (1, GRID_SIZE²)

    logits = mask_logits(logits, _occupied_mask(grid))  # mask occupied cells

    if player_move_count < TEMPERATURE_CUTOFF:
        scaled = logits / TEMPERATURE
        probs = torch.softmax(scaled, dim=-1)           # (1, GRID_SIZE²)
        move = torch.multinomial(probs, num_samples=1).item()
    else:
        move = logits.argmax(dim=-1).item()

    return move


def compute_reward(own_score, opponent_score, won):
    margin = (own_score - opponent_score) / (GRID_SIZE * GRID_SIZE)
    return (1.0 if won else -1.0) + MARGIN_WEIGHT * margin


class SelfPlayRunner:
    def run_game(self, current_network, opponent_network, game_index, greedy=False):
        """
        Run one complete game.
        Even game_index: current_network plays green (first mover).
        Odd game_index:  current_network plays red,  opponent plays green.
        greedy=True: force argmax for every move (used in benchmark evaluation).
        Returns (trajectory, info) where trajectory is a list of
        (state_tensor, move, reward) tuples and info is a dict with
        'current_won' (bool) and 'green_margin' (float).
        """
        grid = Grid(GRID_SIZE)
        current_is_green = (game_index % 2 == 0)
        current_move_count = 0
        opponent_move_count = 0
        steps = []  # (tensor, move, is_current_network)

        for i in range(CELL_BUDGET * 2):
            green_turn = (i % 2 == 0)
            active_colour = 'green' if green_turn else 'red'
            is_current = (green_turn == current_is_green)

            tensor = board_to_tensor(grid, active_colour, 'green')

            if is_current:
                mc = CELL_BUDGET if greedy else current_move_count
                move = select_move(current_network, tensor, grid, mc)
                current_move_count += 1
            else:
                mc = CELL_BUDGET if greedy else opponent_move_count
                move = select_move(opponent_network, tensor, grid, mc)
                opponent_move_count += 1

            row, col = move // GRID_SIZE, move % GRID_SIZE
            if active_colour == 'green':
                grid.green[row, col] = True
            else:
                grid.red[row, col] = True

            steps.append((tensor, move, is_current))

        for _ in range(NUM_GENERATIONS):
            grid.step()

        green_score = grid.count_alive('green')
        red_score = grid.count_alive('red')

        # Red (second mover) wins on tied score, matching TIE_WINNER = 'second'
        green_wins = green_score > red_score

        current_wins = (green_wins == current_is_green)
        own_score = green_score if current_is_green else red_score
        opp_score = red_score if current_is_green else green_score

        current_reward = compute_reward(own_score, opp_score, current_wins)
        opponent_reward = compute_reward(opp_score, own_score, not current_wins)

        trajectory = [
            (tensor, move, current_reward if is_current else opponent_reward)
            for tensor, move, is_current in steps
        ]
        info = {
            'current_won': current_wins,
            'green_margin': (green_score - red_score) / (GRID_SIZE * GRID_SIZE),
        }
        return trajectory, info

    def run_games(self, current_network, opponent_pool, n, greedy=False):
        """
        Run n games, sampling a fresh opponent per game.
        Returns (experiences, stats) where experiences is the concatenated list of
        (state_tensor, move, reward) tuples and stats contains 'n_wins' and
        'mean_margin' (mean green-red normalised margin across games).
        """
        experiences = []
        n_wins = 0
        total_margin = 0.0
        for i in range(n):
            opponent = opponent_pool.sample()
            trajectory, info = self.run_game(current_network, opponent, i, greedy=greedy)
            experiences.extend(trajectory)
            n_wins += int(info['current_won'])
            total_margin += info['green_margin']
        stats = {'n_wins': n_wins, 'mean_margin': total_margin / n}
        return experiences, stats
