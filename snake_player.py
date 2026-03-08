import os.path
import random
import collections
import numpy as np
import torch
from torch import nn, optim
import json


class ReplayBuffer:
    BUFFER_FILE = "replay_buffer.jsonl"

    def __init__(self, capacity=50_000):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, game_over):
        self.buffer.append((state, action, reward, next_state, game_over))

    def sample(self, batch_size: int):
        return random.sample(self.buffer, batch_size)

    def save_to_disk(self):
        with open(self.BUFFER_FILE, "w") as f:
            for (state, action, reward, next_state, done) in self.buffer:
                obj = {
                    "state": state.numpy().tolist(),
                    "action": action,
                    "reward": reward,
                    "next_state": next_state.numpy().tolist(),
                    "done": done
                }
                f.write(json.dumps(obj) + "\n")

    def load_from_disk(self):
        if not os.path.isfile(self.BUFFER_FILE):
            return
        with open(self.BUFFER_FILE, "r") as f:
            for line in f:
                obj = json.loads(line)
                state = torch.tensor(obj["state"]).float().unsqueeze(0)
                next_state = torch.tensor(obj["next_state"]).float().unsqueeze(0)
                self.add(state, obj["action"], obj["reward"], next_state, obj["done"])
        print(f"Loaded {len(self.buffer)} experiences from disk")

    def __len__(self):
        return len(self.buffer)


class LayerNormalization(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 5e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * x_norm + self.shift


class SnakePlayerModel(nn.Module):
    GRID_SIZE = 8

    def __init__(self):
        super().__init__()
        self.dim_in = self.GRID_SIZE ** 2
        self.dim_hidden = 4 * self.dim_in
        self.dim_out = 4
        input_layer = nn.Linear(self.dim_in, self.dim_hidden)
        hidden_layer = nn.Linear(self.dim_hidden, self.dim_hidden)
        output_layer = nn.Linear(self.dim_hidden, self.dim_out)
        self.network = nn.Sequential(
            input_layer,
            nn.ReLU(),
            hidden_layer,
            LayerNormalization(self.dim_hidden),
            nn.ReLU(),
            output_layer
        )

    def forward(self, x):
        return self.network(x)


class Agent:
    LEARNING_RATE = 0.001
    BATCH_SIZE = 64
    GAMMA = 0.9
    EPSILON_START = 1.0
    EPSILON_MIN = 0.05
    EPSILON_DECAY_EPISODES = 500  # linear decay to EPSILON_MIN over this many episodes
    TARGET_UPDATE_FREQ = 1000     # sync target network every N training steps
    WARMUP_STEPS = 1000           # don't train until buffer has this many experiences

    def __init__(self):
        print("Agent initialized")
        self.batch_size = self.BATCH_SIZE
        self.policy_model = SnakePlayerModel()
        self.policy_model.train()
        self.target_model = SnakePlayerModel()
        self.target_model.load_state_dict(self.policy_model.state_dict())
        self.target_model.eval()
        self.replay_buffer = ReplayBuffer(capacity=50_000)
        self.replay_buffer.load_from_disk()
        self.gamma = self.GAMMA
        self.loss_f = nn.MSELoss()
        self.optimizer = optim.Adam(self.policy_model.parameters(), lr=self.LEARNING_RATE)
        self.games = 0
        self.moves = 0
        self.train_steps = 0
        self.loss_avg = None
        self.epsilon = self.EPSILON_START
        self._epsilon_step = (self.EPSILON_START - self.EPSILON_MIN) / self.EPSILON_DECAY_EPISODES

        if os.path.isfile("snake.pt"):
            print("Loading existing model")
            checkpoint = torch.load("snake.pt")
            self.policy_model.load_state_dict(checkpoint["model_state_dict"])
            self.target_model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.games = checkpoint.get("games", 0)
            self.moves = checkpoint.get("moves", 0)
            self.train_steps = checkpoint.get("train_steps", 0)
            self.loss_avg = checkpoint.get("loss_avg", None)
            self.epsilon = checkpoint.get("epsilon", self.EPSILON_START)

    def predict(self, grid) -> int:
        if random.random() < self.epsilon:
            print("Exploring")
            return random.randint(0, 3)

        print("Exploiting")
        x = self._grid_to_vector(grid)
        with torch.no_grad():
            self.policy_model.eval()
            output = self.policy_model(x).squeeze(0)
            self.policy_model.train()
        return torch.argmax(output).item()

    def feedback(self, grid, action, reward, next_grid, game_over):
        print("Move =", action, "Reward =", reward, "Game over =", game_over)
        current_state = self._grid_to_vector(grid)
        next_state = self._grid_to_vector(next_grid)
        self.replay_buffer.add(current_state, action, reward, next_state, game_over)
        self.moves += 1

        if game_over:
            self.games += 1
            # decay epsilon once per episode, linearly
            self.epsilon = max(self.EPSILON_MIN, self.epsilon - self._epsilon_step)
            self.replay_buffer.save_to_disk()
            self._save_checkpoint()

        if len(self.replay_buffer) >= self.WARMUP_STEPS:
            self.train()

    def train(self):
        states, actions, rewards, next_states, game_over = zip(*self.replay_buffer.sample(self.batch_size))
        states = torch.cat(states)
        next_states = torch.cat(next_states)
        dones = torch.tensor(game_over, dtype=torch.float32).unsqueeze(1)

        outputs = self.policy_model(states)
        q_values = torch.gather(outputs, dim=1, index=torch.tensor(actions).unsqueeze(1))

        with torch.no_grad():
            max_q_values = self.target_model(next_states).max(dim=1)[0].unsqueeze(1)

        target_q_values = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1) + self.gamma * max_q_values * (1 - dones)
        loss = self.loss_f(q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        self.loss_avg = loss.item()

        if self.train_steps % self.TARGET_UPDATE_FREQ == 0:
            self.target_model.load_state_dict(self.policy_model.state_dict())
            print(f"Target network synced at step {self.train_steps}")

    def _save_checkpoint(self):
        torch.save({
            "games": self.games,
            "moves": self.moves,
            "train_steps": self.train_steps,
            "loss_avg": self.loss_avg,
            "epsilon": self.epsilon,
            "model_state_dict": self.policy_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }, 'snake.pt')
        print(f"Checkpoint saved — games={self.games} epsilon={self.epsilon:.4f} loss={self.loss_avg}")

    def _grid_to_vector(self, grid):
        flat_array = np.array(grid).flatten()
        return torch.tensor(flat_array).float().unsqueeze(dim=0)
