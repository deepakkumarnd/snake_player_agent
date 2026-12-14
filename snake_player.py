import os
import random
import shutil
import threading

import numpy as np
import torch
from torch import nn, optim

from snake_env import NUM_ACTIONS, STATE_DIM, compute_reward, encode_state

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_VERSION = 2


def checkpoint_path(rows, cols):
    return os.path.join(BASE_DIR, f"snake_{rows}x{cols}.pt")


def buffer_path(rows, cols):
    return os.path.join(BASE_DIR, f"replay_buffer_{rows}x{cols}.npz")


class ReplayBuffer:
    """Ring buffer of pre-encoded transitions stored in numpy arrays."""

    def __init__(self, capacity=50_000, state_dim=STATE_DIM):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
            torch.from_numpy(self.dones[idx]),
        )

    def save(self, path):
        n = self.size
        order = (np.arange(n) + (self.pos if n == self.capacity else 0)) % self.capacity
        np.savez_compressed(
            path, states=self.states[order], actions=self.actions[order],
            rewards=self.rewards[order], next_states=self.next_states[order],
            dones=self.dones[order],
        )

    def load(self, path):
        if not os.path.isfile(path):
            return
        data = np.load(path)
        if data["states"].shape[1] != self.states.shape[1]:
            print("Replay buffer on disk has a different state format, ignoring it")
            return
        for s, a, r, ns, d in zip(data["states"], data["actions"], data["rewards"],
                                  data["next_states"], data["dones"]):
            self.add(s, a, r, ns, d)
        print(f"Loaded {self.size} experiences from disk")

    def __len__(self):
        return self.size


class SnakePlayerModel(nn.Module):
    def __init__(self, dim_in=STATE_DIM, dim_hidden=128, dim_out=NUM_ACTIONS):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_out),
        )

    def forward(self, x):
        return self.network(x)


class Agent:
    """Double DQN agent. Works on raw grids; encoding and reward live in snake_env."""

    LEARNING_RATE = 5e-4
    BATCH_SIZE = 64
    GAMMA = 0.95
    EPSILON_START = 1.0
    EPSILON_MIN = 0.01
    EPSILON_DECAY_EPISODES = 500  # linear decay to EPSILON_MIN over this many games
    TARGET_UPDATE_FREQ = 500      # sync target network every N training steps
    WARMUP_STEPS = 1000           # don't train until buffer has this many experiences
    GRAD_CLIP = 10.0
    SAVE_EVERY_GAMES = 20         # persist checkpoint + buffer every N games (online)

    def __init__(self, rows=8, cols=8, training=True, load=True, epsilon_decay_episodes=None):
        self.rows, self.cols = rows, cols
        self.checkpoint_file = checkpoint_path(rows, cols)
        self.buffer_file = buffer_path(rows, cols)
        self.training = training
        self.lock = threading.Lock()  # FastAPI runs sync endpoints in a threadpool
        self.policy_model = SnakePlayerModel()
        self.target_model = SnakePlayerModel()
        self.target_model.load_state_dict(self.policy_model.state_dict())
        self.target_model.eval()
        self.optimizer = optim.Adam(self.policy_model.parameters(), lr=self.LEARNING_RATE)
        self.loss_f = nn.SmoothL1Loss()  # Huber: robust to the +-10 reward spikes
        self.replay_buffer = ReplayBuffer(capacity=50_000)

        self.games = 0
        self.moves = 0
        self.train_steps = 0
        self.loss_avg = None
        self.epsilon = self.EPSILON_START
        decay_episodes = epsilon_decay_episodes or self.EPSILON_DECAY_EPISODES
        self._epsilon_step = (self.EPSILON_START - self.EPSILON_MIN) / decay_episodes

        if load:
            self._load_checkpoint()
            if training:
                self.replay_buffer.load(self.buffer_file)
        if not training:
            self.epsilon = 0.0
        print(f"Agent initialized ({rows}x{cols}, training={training}, games={self.games}, epsilon={self.epsilon:.3f})")

    # ---- acting -------------------------------------------------------------

    def check_grid(self, grid):
        """Raise ValueError if the grid doesn't match the board size this agent was built for."""
        if len(grid) != self.rows or any(len(row) != self.cols for row in grid):
            got = f"{len(grid)}x{len(grid[0]) if grid else 0}"
            raise ValueError(f"grid is {got}, agent expects {self.rows}x{self.cols}")

    def predict(self, grid) -> int:
        return self.act(encode_state(grid))

    def act(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(NUM_ACTIONS)
        with self.lock, torch.no_grad():
            q = self.policy_model(torch.from_numpy(state).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    # ---- learning -----------------------------------------------------------

    def feedback(self, grid, action, next_grid, game_over):
        """Online entry point (from the Rails frontend). Returns the reward used."""
        reward = compute_reward(grid, next_grid, game_over)
        self.remember(encode_state(grid), action, reward, encode_state(next_grid), game_over)
        if game_over and self.training and self.games % self.SAVE_EVERY_GAMES == 0:
            self.save()
        return reward

    def remember(self, state, action, reward, next_state, game_over):
        if not self.training:
            return
        with self.lock:
            self.replay_buffer.add(state, action, reward, next_state, game_over)
            self.moves += 1
            if len(self.replay_buffer) >= self.WARMUP_STEPS:
                self._train_step()
        if game_over:
            self.end_episode()

    def end_episode(self):
        self.games += 1
        self.epsilon = max(self.EPSILON_MIN, self.epsilon - self._epsilon_step)

    def _train_step(self):
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.BATCH_SIZE)

        q_values = self.policy_model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Double DQN: policy net picks the action, target net evaluates it.
            next_actions = self.policy_model(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_model(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.GAMMA * next_q * (1.0 - dones)

        loss = self.loss_f(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.GRAD_CLIP)
        self.optimizer.step()

        self.train_steps += 1
        value = loss.item()
        self.loss_avg = value if self.loss_avg is None else 0.99 * self.loss_avg + 0.01 * value

        if self.train_steps % self.TARGET_UPDATE_FREQ == 0:
            self.target_model.load_state_dict(self.policy_model.state_dict())

    # ---- persistence --------------------------------------------------------

    def save(self, save_buffer=True):
        with self.lock:
            torch.save({
                "version": CHECKPOINT_VERSION,
                "state_dim": STATE_DIM,
                "rows": self.rows,
                "cols": self.cols,
                "games": self.games,
                "moves": self.moves,
                "train_steps": self.train_steps,
                "loss_avg": self.loss_avg,
                "epsilon": self.epsilon,
                "model_state_dict": self.policy_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            }, self.checkpoint_file)
            if save_buffer:
                self.replay_buffer.save(self.buffer_file)
        print(f"Checkpoint saved to {os.path.basename(self.checkpoint_file)}: games={self.games} epsilon={self.epsilon:.3f} loss={self.loss_avg}")

    def _load_checkpoint(self):
        path = self.checkpoint_file
        if not os.path.isfile(path):
            print(f"No checkpoint {os.path.basename(path)}; starting with an untrained model")
            return
        checkpoint = torch.load(path)
        if checkpoint.get("version") != CHECKPOINT_VERSION or checkpoint.get("state_dim") != STATE_DIM:
            backup = path + ".old"
            shutil.move(path, backup)
            print(f"Incompatible checkpoint moved to {backup}; starting fresh")
            return
        self.policy_model.load_state_dict(checkpoint["model_state_dict"])
        self.target_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.games = checkpoint.get("games", 0)
        self.moves = checkpoint.get("moves", 0)
        self.train_steps = checkpoint.get("train_steps", 0)
        self.loss_avg = checkpoint.get("loss_avg")
        self.epsilon = checkpoint.get("epsilon", self.EPSILON_START)
        print(f"Loaded {os.path.basename(path)}")
