import sys
from grid import Grid
from data_logger import DataLogger

GRID_SIZE = 20
CELL_BUDGET = 20
NUM_GENERATIONS = 128
TIE_WINNER = 'second'
OUTPUT_FILE = "training_data.csv"

# Lines printed by _render_board (GRID_SIZE + 5) plus the input prompt line
_DISPLAY_LINES = GRID_SIZE + 6


def validate_config(cell_budget=None, grid_size=None):
    cb = CELL_BUDGET if cell_budget is None else cell_budget
    gs = GRID_SIZE if grid_size is None else grid_size
    if cb * 2 > gs * gs:
        raise ValueError(
            f"Configuration error: combined cell budget ({cb * 2}) "
            f"exceeds total board cells ({gs * gs}). "
            f"Reduce CELL_BUDGET or increase GRID_SIZE."
        )


class GameState:
    def __init__(self):
        self.grid = Grid(GRID_SIZE)
        self.green_placed = 0
        self.red_placed = 0
        self.moves = []
        self.move_colours = []

    def place(self, colour, row, col):
        """Place a cell for the given colour. Returns (success, error_msg)."""
        if colour == 'green' and self.green_placed >= CELL_BUDGET:
            return False, "Green budget exhausted."
        if colour == 'red' and self.red_placed >= CELL_BUDGET:
            return False, "Red budget exhausted."
        if not self.grid.is_empty(row, col):
            return False, "Cell already occupied."
        if colour == 'green':
            self.grid.green[row, col] = True
            self.green_placed += 1
        else:
            self.grid.red[row, col] = True
            self.red_placed += 1
        self.moves.append(row * GRID_SIZE + col)
        self.move_colours.append(colour)
        return True, None


def _render_board(grid, first_mover, current_colour, green_left, red_left, error):
    """Print board + HUD. Always prints exactly GRID_SIZE + 5 lines."""
    size = grid.size
    print("    " + "".join(f"{c:3d}" for c in range(size)))
    for r in range(size):
        symbols = []
        for c in range(size):
            if grid.green[r, c]:
                symbols.append('G')
            elif grid.red[r, c]:
                symbols.append('R')
            else:
                symbols.append('.')
        print(f"{r:2d}  " + "".join(f"  {s}" for s in symbols))
    print()
    print(f"First mover this game: {first_mover.capitalize()}")
    if current_colour:
        print(f"Turn: {current_colour.capitalize():<5}  |  Green: {green_left:2d} left  |  Red: {red_left:2d} left")
    else:
        print("Placement complete.")
    print(error if error else "")


def _print_result_board(grid):
    size = grid.size
    print("    " + "".join(f"{c:3d}" for c in range(size)))
    for r in range(size):
        symbols = []
        for c in range(size):
            if grid.green[r, c]:
                symbols.append('G')
            elif grid.red[r, c]:
                symbols.append('R')
            else:
                symbols.append('.')
        print(f"{r:2d}  " + "".join(f"  {s}" for s in symbols))


def _determine_winner(green_score, red_score, first_mover):
    if green_score > red_score:
        return 'green'
    if red_score > green_score:
        return 'red'
    second_mover = 'red' if first_mover == 'green' else 'green'
    return second_mover if TIE_WINNER == 'second' else first_mover


def run_game(game_number, logger):
    first_mover = 'green' if game_number % 2 == 0 else 'red'
    state = GameState()
    current_colour = first_mover
    last_error = ''
    first_print = True

    while state.green_placed < CELL_BUDGET or state.red_placed < CELL_BUDGET:
        if current_colour == 'green' and state.green_placed >= CELL_BUDGET:
            current_colour = 'red'
            continue
        if current_colour == 'red' and state.red_placed >= CELL_BUDGET:
            current_colour = 'green'
            continue

        if not first_print:
            sys.stdout.write(f"\033[{_DISPLAY_LINES}A\033[J")
            sys.stdout.flush()

        _render_board(
            state.grid, first_mover, current_colour,
            CELL_BUDGET - state.green_placed,
            CELL_BUDGET - state.red_placed,
            last_error,
        )
        first_print = False
        last_error = ''

        raw = input("Enter row,col: ")

        try:
            parts = raw.strip().split(',')
            row, col = int(parts[0].strip()), int(parts[1].strip())
        except (ValueError, IndexError):
            last_error = f"Invalid input. Use row,col format (e.g. 5,10)."
            continue

        if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
            last_error = f"Out of range. Row and col must be 0-{GRID_SIZE - 1}."
            continue

        ok, err = state.place(current_colour, row, col)
        if not ok:
            last_error = err
            continue

        current_colour = 'red' if current_colour == 'green' else 'green'

    # Show final placement board
    sys.stdout.write(f"\033[{_DISPLAY_LINES}A\033[J")
    sys.stdout.flush()
    _render_board(state.grid, first_mover, None, 0, 0, '')

    init_green = state.grid.green.copy()
    init_red = state.grid.red.copy()

    for _ in range(NUM_GENERATIONS):
        state.grid.step()

    green_score = state.grid.count_alive('green')
    red_score = state.grid.count_alive('red')
    winner = _determine_winner(green_score, red_score, first_mover)

    print()
    _print_result_board(state.grid)
    print()
    print(f"Green: {green_score} cells   Red: {red_score} cells   Winner: {winner.capitalize()}")
    print()

    while True:
        choice = input("[s] Save & play again  [q] Quit\n> ").strip().lower()
        if choice == 's':
            logger.save(first_mover, init_green, init_red, state.moves,
                        green_score, red_score, winner)
            return True
        if choice == 'q':
            return False
        print("Enter 's' or 'q'.")


def main():
    validate_config()
    logger = DataLogger(GRID_SIZE, CELL_BUDGET, OUTPUT_FILE)
    game_number = 0
    while True:
        play_again = run_game(game_number, logger)
        if not play_again:
            break
        game_number += 1


if __name__ == '__main__':
    main()
