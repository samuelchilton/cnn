import numpy as np


class Grid:
    def __init__(self, size):
        self.size = size
        self.green = np.zeros((size, size), dtype=np.bool_)
        self.red = np.zeros((size, size), dtype=np.bool_)

    def _count_neighbors(self, g):
        n = np.zeros((self.size, self.size), dtype=np.int8)
        n[1:,  1:]  += g[:-1, :-1]
        n[1:,  :]   += g[:-1, :]
        n[1:,  :-1] += g[:-1, 1:]
        n[:,   1:]  += g[:,   :-1]
        n[:,   :-1] += g[:,   1:]
        n[:-1, 1:]  += g[1:,  :-1]
        n[:-1, :]   += g[1:,  :]
        n[:-1, :-1] += g[1:,  1:]
        return n

    def step(self):
        g = self.green.astype(np.int8)
        r = self.red.astype(np.int8)
        green_n = self._count_neighbors(g)
        red_n = self._count_neighbors(r)

        survive_green = self.green & ((green_n == 2) | (green_n == 3))
        survive_red = self.red & ((red_n == 2) | (red_n == 3))

        dead = ~self.green & ~self.red
        born_green = dead & (green_n == 3) & (red_n != 3)
        born_red = dead & (red_n == 3) & (green_n != 3)

        self.green = survive_green | born_green
        self.red = survive_red | born_red

    def count_alive(self, colour):
        if colour == 'green':
            return int(np.sum(self.green))
        return int(np.sum(self.red))

    def is_empty(self, row, col):
        return not self.green[row, col] and not self.red[row, col]
