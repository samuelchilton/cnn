import csv
import os


class DataLogger:
    def __init__(self, grid_size, cell_budget, output_file):
        self.grid_size = grid_size
        self.cell_budget = cell_budget
        self.output_file = output_file

    def _header(self):
        n = self.grid_size * self.grid_size
        k = self.cell_budget * 2
        cols = ['first_mover']
        cols += [f'green_cell_{i}' for i in range(n)]
        cols += [f'red_cell_{i}' for i in range(n)]
        cols += [f'move_{i}' for i in range(k)]
        cols += ['green_score', 'red_score', 'winner']
        return cols

    def save(self, first_mover, green_board, red_board, moves, green_score, red_score, winner):
        file_exists = os.path.exists(self.output_file)
        with open(self.output_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(self._header())
            row = [first_mover]
            row += green_board.ravel().astype(int).tolist()
            row += red_board.ravel().astype(int).tolist()
            row += list(moves)
            row += [green_score, red_score, winner]
            writer.writerow(row)
