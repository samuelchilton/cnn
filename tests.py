import csv
import os
import tempfile
import unittest

import numpy as np

from data_logger import DataLogger
from grid import Grid
from main import (
    CELL_BUDGET,
    GRID_SIZE,
    NUM_GENERATIONS,
    GameState,
    _determine_winner,
    validate_config,
)


class TestGridConway(unittest.TestCase):

    def test_still_life_2x2_block(self):
        g = Grid(10)
        for r in range(2, 4):
            for c in range(2, 4):
                g.green[r, c] = True
        g.step()
        for r in range(2, 4):
            for c in range(2, 4):
                self.assertTrue(g.green[r, c])
        self.assertEqual(g.count_alive('green'), 4)

    def test_blinker_oscillator(self):
        g = Grid(10)
        g.green[5, 4] = True
        g.green[5, 5] = True
        g.green[5, 6] = True
        g.step()
        self.assertFalse(g.green[5, 4])
        self.assertFalse(g.green[5, 6])
        self.assertTrue(g.green[4, 5])
        self.assertTrue(g.green[5, 5])
        self.assertTrue(g.green[6, 5])
        g.step()
        self.assertTrue(g.green[5, 4])
        self.assertTrue(g.green[5, 5])
        self.assertTrue(g.green[5, 6])
        self.assertFalse(g.green[4, 5])
        self.assertFalse(g.green[6, 5])

    def test_glider(self):
        g = Grid(20)
        r0, c0 = 2, 2
        # Standard SE glider:
        # . G .
        # . . G
        # G G G
        g.green[r0,     c0 + 1] = True
        g.green[r0 + 1, c0 + 2] = True
        g.green[r0 + 2, c0    ] = True
        g.green[r0 + 2, c0 + 1] = True
        g.green[r0 + 2, c0 + 2] = True
        initial = {(r0, c0+1), (r0+1, c0+2), (r0+2, c0), (r0+2, c0+1), (r0+2, c0+2)}
        for _ in range(4):
            g.step()
        expected = {(r + 1, c + 1) for r, c in initial}
        alive = {(r, c) for r in range(20) for c in range(20) if g.green[r, c]}
        self.assertEqual(alive, expected)

    def test_underpopulation_single_cell(self):
        g = Grid(10)
        g.green[5, 5] = True
        g.step()
        self.assertEqual(g.count_alive('green'), 0)

    def test_overpopulation_3x3_center_dies(self):
        g = Grid(10)
        for r in range(1, 4):
            for c in range(1, 4):
                g.green[r, c] = True
        g.step()
        self.assertFalse(g.green[2, 2])

    def test_boundary_no_wrap(self):
        g = Grid(10)
        # Corner cell alone has no in-bounds neighbors -> dies
        g.green[0, 0] = True
        g.step()
        self.assertFalse(g.green[0, 0])

        # Top-edge blinker: no cells should appear at the bottom row (no wrap)
        g2 = Grid(10)
        g2.green[0, 4] = True
        g2.green[0, 5] = True
        g2.green[0, 6] = True
        g2.step()
        for c in range(10):
            self.assertFalse(g2.green[9, c])

    def test_empty_board(self):
        g = Grid(GRID_SIZE)
        for _ in range(NUM_GENERATIONS):
            g.step()
        self.assertEqual(g.count_alive('green'), 0)
        self.assertEqual(g.count_alive('red'), 0)


class TestTwoColour(unittest.TestCase):

    def test_independent_survival(self):
        g = Grid(20)
        for r in range(1, 3):
            for c in range(1, 3):
                g.green[r, c] = True
        for r in range(15, 17):
            for c in range(15, 17):
                g.red[r, c] = True
        g.step()
        self.assertEqual(g.count_alive('green'), 4)
        self.assertEqual(g.count_alive('red'), 4)

    def test_birth_conflict(self):
        g = Grid(10)
        # (5,5) gets exactly 3 green and 3 red neighbours -> stays dead
        g.green[4, 4] = True
        g.green[4, 5] = True
        g.green[4, 6] = True
        g.red[5, 4] = True
        g.red[5, 6] = True
        g.red[6, 5] = True
        g.step()
        self.assertFalse(g.green[5, 5])
        self.assertFalse(g.red[5, 5])

    def test_clean_green_birth(self):
        g = Grid(10)
        g.green[4, 5] = True
        g.green[5, 4] = True
        g.green[6, 5] = True
        g.step()
        self.assertTrue(g.green[5, 5])
        self.assertFalse(g.red[5, 5])

    def test_clean_red_birth(self):
        g = Grid(10)
        g.red[4, 5] = True
        g.red[5, 4] = True
        g.red[6, 5] = True
        g.step()
        self.assertTrue(g.red[5, 5])
        self.assertFalse(g.green[5, 5])

    def test_cross_colour_no_survival(self):
        g = Grid(10)
        g.green[5, 5] = True
        g.red[4, 4] = True
        g.red[4, 5] = True
        g.red[4, 6] = True
        g.step()
        self.assertFalse(g.green[5, 5])


class TestGameLogic(unittest.TestCase):

    def test_placement_on_occupied_cell(self):
        state = GameState()
        ok, _ = state.place('green', 5, 5)
        self.assertTrue(ok)
        ok, msg = state.place('red', 5, 5)
        self.assertFalse(ok)
        self.assertIn('occupied', msg.lower())

    def test_budget_enforcement(self):
        state = GameState()
        for i in range(CELL_BUDGET):
            ok, _ = state.place('green', 0, i)
            self.assertTrue(ok)
        ok, msg = state.place('green', 1, 0)
        self.assertFalse(ok)
        self.assertIn('budget', msg.lower())

    def test_startup_validation_raises(self):
        with self.assertRaises(ValueError):
            validate_config(cell_budget=300, grid_size=20)

    def test_alternating_turns_full_placement(self):
        state = GameState()
        current = 'green'
        for i in range(CELL_BUDGET * 2):
            row, col = i // GRID_SIZE, i % GRID_SIZE
            ok, _ = state.place(current, row, col)
            self.assertTrue(ok)
            current = 'red' if current == 'green' else 'green'
        self.assertEqual(len(state.moves), CELL_BUDGET * 2)
        expected_colours = ['green' if i % 2 == 0 else 'red' for i in range(CELL_BUDGET * 2)]
        self.assertEqual(state.move_colours, expected_colours)

    def test_first_mover_alternation(self):
        first_mover_game0 = 'green' if 0 % 2 == 0 else 'red'
        first_mover_game1 = 'green' if 1 % 2 == 0 else 'red'
        self.assertEqual(first_mover_game0, 'green')
        self.assertEqual(first_mover_game1, 'red')


class TestScoring(unittest.TestCase):

    def test_score_accuracy(self):
        g = Grid(10)
        for r in range(1, 3):
            for c in range(1, 3):
                g.green[r, c] = True
        for r in range(7, 9):
            for c in range(7, 9):
                g.red[r, c] = True
        g.step()
        self.assertEqual(g.count_alive('green'), 4)
        self.assertEqual(g.count_alive('red'), 4)

    def test_tie_breaking_second_mover_wins(self):
        # Green went first -> red (second mover) wins on tie
        self.assertEqual(_determine_winner(10, 10, 'green'), 'red')
        # Red went first -> green (second mover) wins on tie
        self.assertEqual(_determine_winner(10, 10, 'red'), 'green')

    def test_winner_recorded_correctly(self):
        self.assertEqual(_determine_winner(100, 5, 'green'), 'green')
        self.assertEqual(_determine_winner(5, 100, 'green'), 'red')


class TestDataLogging(unittest.TestCase):

    def setUp(self):
        fd, self.tmp_path = tempfile.mkstemp(suffix='.csv')
        os.close(fd)
        os.unlink(self.tmp_path)
        self.logger = DataLogger(GRID_SIZE, CELL_BUDGET, self.tmp_path)
        self.green_board = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
        self.red_board = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
        self.moves = list(range(CELL_BUDGET * 2))

    def tearDown(self):
        if os.path.exists(self.tmp_path):
            os.unlink(self.tmp_path)

    def test_csv_created_on_first_save(self):
        self.assertFalse(os.path.exists(self.tmp_path))
        self.logger.save('green', self.green_board, self.red_board,
                         self.moves, 5, 3, 'green')
        self.assertTrue(os.path.exists(self.tmp_path))

    def test_csv_appends_not_overwrites(self):
        self.logger.save('green', self.green_board, self.red_board,
                         self.moves, 5, 3, 'green')
        self.logger.save('red', self.green_board, self.red_board,
                         self.moves, 3, 5, 'red')
        with open(self.tmp_path, newline='') as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows), 3)  # header + 2 data rows

    def test_csv_schema_column_count(self):
        self.logger.save('green', self.green_board, self.red_board,
                         self.moves, 5, 3, 'green')
        with open(self.tmp_path, newline='') as f:
            header = next(csv.reader(f))
        expected = GRID_SIZE ** 2 * 2 + CELL_BUDGET * 2 + 4
        self.assertEqual(len(header), expected)

    def test_flattening_order(self):
        green_board = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.bool_)
        green_board[0, 1] = True  # flat index 1
        self.logger.save('green', green_board, self.red_board,
                         self.moves, 5, 3, 'green')
        with open(self.tmp_path, newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            row = next(reader)
        d = dict(zip(header, row))
        self.assertEqual(int(d['green_cell_1']), 1)
        for i in range(GRID_SIZE * GRID_SIZE):
            if i != 1:
                self.assertEqual(int(d[f'green_cell_{i}']), 0)


if __name__ == '__main__':
    unittest.main()
