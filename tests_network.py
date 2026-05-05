import os
import random
import tempfile
import unittest

import numpy as np
import torch

import checkpoint as ckpt_module
from checkpoint import load_checkpoint, save_checkpoint
from grid import Grid
from network import PolicyNetwork, mask_logits
from opponent_pool import OpponentPool, RandomAgent
from self_play import SelfPlayRunner, board_to_tensor, compute_reward
from trainer import (
    CELL_BUDGET, GRID_SIZE, LEARNING_RATE, MARGIN_WEIGHT,
    reinforce_update,
)


class TestNetwork(unittest.TestCase):

    def setUp(self):
        self.net = PolicyNetwork()

    def test_output_shape(self):
        x = torch.randn(4, 3, GRID_SIZE, GRID_SIZE)
        logits = self.net(x)
        self.assertEqual(logits.shape, (4, GRID_SIZE * GRID_SIZE))

    def test_illegal_move_masking(self):
        grid = Grid(GRID_SIZE)
        grid.green[0, 0] = True
        grid.red[1, 1] = True
        occupied = (grid.green | grid.red).ravel()

        logits = torch.zeros(1, GRID_SIZE * GRID_SIZE)
        masked = mask_logits(logits, occupied)

        self.assertEqual(masked[0, 0].item(), float('-inf'))
        self.assertEqual(masked[0, 1 * GRID_SIZE + 1].item(), float('-inf'))

        probs = torch.softmax(masked, dim=-1)
        self.assertAlmostEqual(probs[0, 0].item(), 0.0)
        self.assertAlmostEqual(probs[0, 1 * GRID_SIZE + 1].item(), 0.0)

    def test_perspective_remapping(self):
        grid = Grid(GRID_SIZE)
        grid.green[5, 5] = True

        tensor_green = board_to_tensor(grid, 'green', 'green')
        tensor_red   = board_to_tensor(grid, 'red',   'green')

        # From green's view: plane 0 has the green cell, plane 1 is empty.
        # From red's view:   plane 0 is empty,           plane 1 has the green cell.
        self.assertFalse(torch.equal(tensor_green[0, 0], tensor_red[0, 0]))
        self.assertFalse(torch.equal(tensor_green[0, 1], tensor_red[0, 1]))

    def test_no_nans(self):
        x = torch.randn(4, 3, GRID_SIZE, GRID_SIZE)
        logits = self.net(x)
        self.assertFalse(torch.isnan(logits).any())


class TestSelfPlay(unittest.TestCase):

    def setUp(self):
        self.runner = SelfPlayRunner()
        self.net    = PolicyNetwork()
        self.opp    = RandomAgent()

    def test_game_length(self):
        trajectory, _ = self.runner.run_game(self.net, self.opp, game_index=0)
        self.assertEqual(len(trajectory), CELL_BUDGET * 2)

    def test_no_illegal_moves(self):
        for g in range(10):
            trajectory, _ = self.runner.run_game(self.net, self.opp, game_index=g)
            moves = [m for _, m, _ in trajectory]
            self.assertEqual(
                len(moves), len(set(moves)),
                f'Game {g} contains duplicate cell indices: {moves}',
            )

    def test_reward_assignment(self):
        # game_index=0: current network plays green (even steps 0,2,4,…)
        trajectory, info = self.runner.run_game(self.net, self.opp, game_index=0)

        current_rewards  = [r for i, (_, _, r) in enumerate(trajectory) if i % 2 == 0]
        opponent_rewards = [r for i, (_, _, r) in enumerate(trajectory) if i % 2 == 1]

        # Every move by the same player carries an identical reward
        self.assertEqual(len(set(current_rewards)),  1, 'Current player rewards not uniform')
        self.assertEqual(len(set(opponent_rewards)), 1, 'Opponent rewards not uniform')

        current_r  = current_rewards[0]
        opponent_r = opponent_rewards[0]

        if info['current_won']:
            self.assertGreater(current_r,  0, 'Winner reward should be positive')
            self.assertLess   (opponent_r, 0, 'Loser reward should be negative')
        else:
            self.assertLess   (current_r,  0, 'Loser reward should be negative')
            self.assertGreater(opponent_r, 0, 'Winner reward should be positive')

    def test_first_mover_alternation(self):
        # Game 0: current_network is green (first mover).
        # Step 0 is green's turn; plane 2 = all 1s for first mover.
        traj0, _ = self.runner.run_game(self.net, self.opp, game_index=0)
        state0 = traj0[0][0]   # (1, 3, H, W) — current network's first turn
        self.assertGreater(
            state0[0, 2].sum().item(), 0,
            'Game 0: current network (green) should have first-mover plane set',
        )

        # Game 1: current_network is red (second mover).
        # Step 1 is red's turn; plane 2 = all 0s for second mover.
        traj1, _ = self.runner.run_game(self.net, self.opp, game_index=1)
        state1 = traj1[1][0]   # (1, 3, H, W) — current network's first turn
        self.assertEqual(
            state1[0, 2].sum().item(), 0,
            'Game 1: current network (red) should have first-mover plane unset',
        )


class TestReward(unittest.TestCase):

    def test_win_reward_greater_than_loss_reward(self):
        # For the same game, winner's reward > loser's reward for every score pair.
        for own, opp in [(300, 100), (201, 200), (400, 0), (0, 400), (200, 200)]:
            win_r  = compute_reward(own, opp, won=True)
            loss_r = compute_reward(opp, own, won=False)
            self.assertGreater(
                win_r, loss_r,
                f'Win reward {win_r} not > loss reward {loss_r} (own={own}, opp={opp})',
            )

    def test_margin_normalisation(self):
        lo = -(1.0 + MARGIN_WEIGHT)
        hi =  (1.0 + MARGIN_WEIGHT)
        for own in [0, 200, 400]:
            for opp in [0, 200, 400]:
                for won in [True, False]:
                    r = compute_reward(own, opp, won)
                    self.assertGreaterEqual(r, lo - 1e-9,
                        f'Reward {r} below lower bound for own={own}, opp={opp}, won={won}')
                    self.assertLessEqual   (r, hi + 1e-9,
                        f'Reward {r} above upper bound for own={own}, opp={opp}, won={won}')


class TestCheckpointing(unittest.TestCase):

    def test_save_and_load_weights(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ckpt.pt')
            net1 = PolicyNetwork()
            opt1 = torch.optim.Adam(net1.parameters())
            save_checkpoint(path, 5, net1, opt1, OpponentPool(), 0.0)

            net2 = PolicyNetwork()
            opt2 = torch.optim.Adam(net2.parameters())
            load_checkpoint(path, net2, opt2, OpponentPool())

            for k, v in net1.state_dict().items():
                self.assertTrue(
                    torch.equal(v, net2.state_dict()[k]),
                    f'Weight mismatch after load for parameter: {k}',
                )

    def test_config_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ckpt.pt')
            net = PolicyNetwork()
            opt = torch.optim.Adam(net.parameters())
            save_checkpoint(path, 1, net, opt, OpponentPool(), 0.0)

            original = ckpt_module._current_config
            ckpt_module._current_config = lambda: {**original(), 'GRID_SIZE': 15}
            try:
                with self.assertRaises(ValueError):
                    load_checkpoint(path, net, opt, OpponentPool())
            finally:
                ckpt_module._current_config = original

    def test_resume_iteration(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'ckpt.pt')
            net = PolicyNetwork()
            opt = torch.optim.Adam(net.parameters())
            save_checkpoint(path, 5, net, opt, OpponentPool(), 0.0)
            next_iter = load_checkpoint(path, net, opt, OpponentPool())
            self.assertEqual(next_iter, 6)

    def test_opponent_pool_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            pool = OpponentPool()
            # Start with RandomAgent; add two checkpoint networks
            for i in range(2):
                p = os.path.join(d, f'pool_{i}.pt')
                tmp = PolicyNetwork()
                save_checkpoint(p, i, tmp, torch.optim.Adam(tmp.parameters()),
                                OpponentPool(), 0.0)
                pool.add(p)

            main_path = os.path.join(d, 'main.pt')
            net = PolicyNetwork()
            opt = torch.optim.Adam(net.parameters())
            save_checkpoint(main_path, 10, net, opt, pool, 0.0)

            pool2 = OpponentPool()
            load_checkpoint(main_path, net, opt, pool2)
            self.assertEqual(pool2.get_paths(), pool.get_paths())


class TestTraining(unittest.TestCase):
    """Slow tests — may be run separately with: python tests_network.py TestTraining"""

    def test_gradient_flow(self):
        torch.manual_seed(0)
        net = PolicyNetwork()
        opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)

        net.eval()
        experiences, _ = SelfPlayRunner().run_games(net, OpponentPool(), n=4)
        net.train()
        reinforce_update(net, opt, experiences[:CELL_BUDGET], baseline=0.0)

        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, f'Parameter {name} has no gradient')

    def test_loss_decreases(self):
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)

        net      = PolicyNetwork()
        opt      = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
        pool     = OpponentPool()
        runner   = SelfPlayRunner()
        baseline = 0.0
        GAMES    = 64
        EPOCHS   = 5

        iter_losses = []
        for _ in range(3):
            net.eval()
            experiences, _ = runner.run_games(net, pool, GAMES)
            net.train()
            random.shuffle(experiences)
            losses = []
            for _ in range(EPOCHS):
                for start in range(0, len(experiences), CELL_BUDGET):
                    batch = experiences[start : start + CELL_BUDGET]
                    if batch:
                        losses.append(reinforce_update(net, opt, batch, baseline))
            iter_losses.append(sum(losses) / len(losses))
            mean_reward = sum(r for _, _, r in experiences) / len(experiences)
            baseline = 0.99 * baseline + 0.01 * mean_reward

        self.assertLess(
            iter_losses[2], iter_losses[0],
            f'Loss did not decrease over 3 iterations: {[f"{l:.3f}" for l in iter_losses]}',
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
