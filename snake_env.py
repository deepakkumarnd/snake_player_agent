"""
Game rules shared by the agent and the offline trainer.

The simulator mirrors app/javascript/controllers/snake_controller.js in the
Rails frontend exactly (grid encoding, move semantics, collision rules), so a
model trained offline behaves the same when served to the browser.
"""
import random
from collections import deque

import numpy as np

EMPTY, TAIL, HEAD, FOOD = 0, 1, 2, 3

# Action index -> (row delta, col delta). Index + 1 is the frontend move code:
# 1 = LEFT, 2 = RIGHT, 3 = UP, 4 = DOWN.
ACTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
NUM_ACTIONS = len(ACTIONS)

REWARD_DEATH = -10.0
REWARD_FOOD = 10.0
REWARD_CLOSER = 1.0    # symmetric shaping: a loop around the food nets 0,
REWARD_FARTHER = -1.0  # so the snake can't farm reward by circling


def _find(grid, value):
    pos = np.argwhere(grid == value)
    return tuple(pos[0]) if len(pos) else None


def _snake_length(grid):
    return int(np.count_nonzero((grid == HEAD) | (grid == TAIL)))


def _is_blocked(grid, r, c):
    rows, cols = grid.shape
    return not (0 <= r < rows and 0 <= c < cols) or grid[r, c] == TAIL


def _reachable_fraction(grid, start):
    """Fraction of free cells reachable from `start` (flood fill). Helps the
    snake avoid moving into pockets it can't get out of."""
    rows, cols = grid.shape
    free_total = int(np.count_nonzero((grid == EMPTY) | (grid == FOOD)))
    if free_total == 0:
        return 0.0
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ACTIONS:
            n = (r + dr, c + dc)
            if n not in seen and not _is_blocked(grid, *n) and grid[n] != HEAD:
                seen.add(n)
                queue.append(n)
    return len(seen) / free_total


STATE_DIM = 13


def encode_state(grid) -> np.ndarray:
    """Turn a raw grid into a compact feature vector.

    Uses absolute directions (LEFT, RIGHT, UP, DOWN), matching the action space:
      [0:4]   immediate danger (wall or body) for each move
      [4:8]   food is left / right / up / down of the head
      [8:12]  fraction of free space reachable after each move (0 if deadly)
      [12]    snake length normalised by board size
    """
    grid = np.asarray(grid, dtype=np.int8)
    head = _find(grid, HEAD)
    food = _find(grid, FOOD)
    features = np.zeros(STATE_DIM, dtype=np.float32)
    if head is None:
        return features

    hr, hc = head
    for i, (dr, dc) in enumerate(ACTIONS):
        r, c = hr + dr, hc + dc
        if _is_blocked(grid, r, c):
            features[i] = 1.0
        else:
            features[8 + i] = _reachable_fraction(grid, (r, c))

    if food is not None:
        fr, fc = food
        features[4] = fc < hc
        features[5] = fc > hc
        features[6] = fr < hr
        features[7] = fr > hr

    features[12] = _snake_length(grid) / grid.size
    return features


def compute_reward(prev_grid, grid, game_over) -> float:
    """Reward for the transition prev_grid -> grid, derived only from the grids
    so online play (via Rails) and offline training use identical rewards."""
    if game_over:
        return REWARD_DEATH
    prev_grid = np.asarray(prev_grid)
    grid = np.asarray(grid)
    if _snake_length(grid) > _snake_length(prev_grid):
        return REWARD_FOOD

    prev_head, head, food = _find(prev_grid, HEAD), _find(grid, HEAD), _find(grid, FOOD)
    if prev_head is None or head is None or food is None:
        return 0.0
    before = abs(prev_head[0] - food[0]) + abs(prev_head[1] - food[1])
    after = abs(head[0] - food[0]) + abs(head[1] - food[1])
    return REWARD_CLOSER if after < before else REWARD_FARTHER


class SnakeEnv:
    """Python port of the browser game, for fast offline training."""

    def __init__(self, rows=8, cols=8, max_steps_without_food=None, seed=None):
        self.rows, self.cols = rows, cols
        # Stops episodes where the snake loops forever without eating.
        self.max_steps_without_food = max_steps_without_food or 4 * rows * cols
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        self._set(self._random_empty(), FOOD)
        head = self._random_empty()
        self._set(head, HEAD)
        self.body = [head]  # body[0] is the head
        self.score = 0
        self.steps_since_food = 0
        return self.grid.copy()

    def step(self, action):
        """Returns (next_grid, game_over, truncated)."""
        dr, dc = ACTIONS[action]
        hr, hc = self.body[0]
        target = (hr + dr, hc + dc)
        self.steps_since_food += 1

        r, c = target
        if not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[target] == TAIL:
            # Matches the JS: the frontend checks the grid *before* the tail
            # moves, so stepping onto the last tail segment is also a death.
            return self.grid.copy(), True, False

        if self.grid[target] == FOOD:
            self._set(self.body[0], TAIL)
            self.body.insert(0, target)
            self._set(target, HEAD)
            self.score += 1
            self.steps_since_food = 0
            empty = self._random_empty()
            if empty is None:  # board full: the snake won
                return self.grid.copy(), True, False
            self._set(empty, FOOD)
        else:
            self.body.insert(0, target)
            self._set(self.body.pop(), EMPTY)
            for seg in self.body:
                self._set(seg, TAIL)
            self._set(self.body[0], HEAD)

        truncated = self.steps_since_food >= self.max_steps_without_food
        return self.grid.copy(), False, truncated

    def _set(self, pos, value):
        self.grid[pos] = value

    def _random_empty(self):
        cells = [tuple(p) for p in np.argwhere(self.grid == EMPTY)]
        return self.rng.choice(cells) if cells else None
