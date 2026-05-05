"""
Replay a game between a trained network checkpoint and a random opponent.

Usage:
    python3 replay.py checkpoints/checkpoint_0050.pt
    python3 replay.py checkpoints/checkpoint_0050.pt --game 1   # network plays red
    python3 replay.py checkpoints/checkpoint_0050.pt --sampled  # use temperature sampling
"""

import argparse
import os
import sys

import torch

# ANSI colour codes
_GREEN  = '\033[92m'
_RED    = '\033[91m'
_BOLD   = '\033[1m'
_DIM    = '\033[2m'
_RESET  = '\033[0m'


def _clear():
    os.system('clear' if os.name == 'posix' else 'cls')


def _render_board(grid, last_move=None):
    from trainer import GRID_SIZE
    size = GRID_SIZE

    # Column header
    print('     ' + ''.join(f'{c:>3}' for c in range(size)))
    print('    +' + '---' * size)

    for row in range(size):
        row_str = f'{row:2d}  |'
        for col in range(size):
            idx = row * size + col
            is_last = (last_move is not None and idx == last_move)
            if grid.green[row, col]:
                cell = f'{_BOLD}{_GREEN}G{_RESET}' if is_last else f'{_GREEN}G{_RESET}'
            elif grid.red[row, col]:
                cell = f'{_BOLD}{_RED}R{_RESET}' if is_last else f'{_RED}R{_RESET}'
            else:
                cell = f'{_DIM}.{_RESET}'
            row_str += f'  {cell}'
        print(row_str)


def _pause(prompt='Press Enter to continue...'):
    try:
        input(f'\n{prompt}')
    except KeyboardInterrupt:
        print('\nQuitting.')
        sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description='Step through a network vs random agent game.')
    parser.add_argument('checkpoint', help='Path to a checkpoint .pt file')
    parser.add_argument('--game', type=int, default=0,
                        help='Game index (even = network plays green/first, odd = network plays red)')
    parser.add_argument('--sampled', action='store_true',
                        help='Use temperature sampling instead of greedy play')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f'Checkpoint not found: {args.checkpoint}')
        sys.exit(1)

    from network import PolicyNetwork
    from opponent_pool import RandomAgent
    from grid import Grid
    from self_play import board_to_tensor, select_move
    from trainer import GRID_SIZE, CELL_BUDGET, NUM_GENERATIONS

    # Load network
    net = PolicyNetwork()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    net.load_state_dict(state['model_state_dict'])
    net.eval()
    saved_iter = state.get('iteration', '?')

    random_agent = RandomAgent()

    game_index      = args.game
    greedy          = not args.sampled
    current_is_green = (game_index % 2 == 0)
    network_colour   = 'GREEN' if current_is_green else 'RED'
    opponent_colour  = 'RED'   if current_is_green else 'GREEN'

    grid = Grid(GRID_SIZE)
    net_move_count = 0
    opp_move_count = 0

    _clear()
    print(f'{_BOLD}Network checkpoint:{_RESET} {args.checkpoint}  (iteration {saved_iter})')
    print(f'{_BOLD}Network plays:{_RESET}     {_GREEN if current_is_green else _RED}{network_colour}{_RESET}')
    print(f'{_BOLD}Random agent plays:{_RESET} {_RED if current_is_green else _GREEN}{opponent_colour}{_RESET}')
    print(f'{_BOLD}Move selection:{_RESET}    {"greedy" if greedy else "temperature sampling"}')
    _pause('Press Enter to start...')

    # --- Placement phase ---
    for i in range(CELL_BUDGET * 2):
        green_turn   = (i % 2 == 0)
        active_colour = 'green' if green_turn else 'red'
        is_network   = (green_turn == current_is_green)

        tensor = board_to_tensor(grid, active_colour, 'green')

        if is_network:
            move_count = CELL_BUDGET if greedy else net_move_count
            move = select_move(net, tensor, grid, move_count)
            net_move_count += 1
            player_label = f'Network  ({_GREEN if current_is_green else _RED}{network_colour}{_RESET})'
        else:
            move = select_move(random_agent, tensor, grid, opp_move_count)
            opp_move_count += 1
            player_label = f'Random   ({_RED if current_is_green else _GREEN}{opponent_colour}{_RESET})'

        row, col = move // GRID_SIZE, move % GRID_SIZE
        if active_colour == 'green':
            grid.green[row, col] = True
        else:
            grid.red[row, col] = True

        _clear()
        print(f'{_BOLD}Move {i+1:2d}/{CELL_BUDGET*2}{_RESET}  —  {player_label}  placed at ({row}, {col})\n')
        _render_board(grid, last_move=move)

        green_placed = int(grid.green.sum())
        red_placed   = int(grid.red.sum())
        print(f'\n{_GREEN}Green placed: {green_placed:2d}{_RESET}   {_RED}Red placed: {red_placed:2d}{_RESET}')

        if i < CELL_BUDGET * 2 - 1:
            _pause()
        else:
            _pause('All cells placed. Press Enter to run simulation...')

    # --- Simulation phase ---
    _clear()
    print(f'Running {NUM_GENERATIONS} generations...\n')
    _render_board(grid)

    for _ in range(NUM_GENERATIONS):
        grid.step()

    green_score = grid.count_alive('green')
    red_score   = grid.count_alive('red')

    if green_score > red_score:
        winner       = 'GREEN'
        network_won  = current_is_green
    elif red_score > green_score:
        winner       = 'RED'
        network_won  = not current_is_green
    else:
        winner       = 'RED (tie → second mover wins)'
        network_won  = not current_is_green

    _clear()
    print(f'{_BOLD}Final board after {NUM_GENERATIONS} generations:{_RESET}\n')
    _render_board(grid)
    print(f'\n{_GREEN}Green: {green_score} cells{_RESET}   {_RED}Red: {red_score} cells{_RESET}')
    print(f'Winner:  {_BOLD}{winner}{_RESET}')
    print(f'Network: {_BOLD}{"WON ✓" if network_won else "LOST ✗"}{_RESET}')


if __name__ == '__main__':
    main()
