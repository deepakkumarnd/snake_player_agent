"""
Offline trainer: plays thousands of games against a Python copy of the
frontend's rules, then writes snake.pt for the FastAPI server to load.

    python train.py --games 3000                       # train 8x8 (continues from snake_8x8.pt)
    python train.py --rows 12 --cols 12 --games 3000   # train 12x12 -> snake_12x12.pt
    python train.py --rows 12 --cols 12 --init-from 8x8   # start 12x12 from the 8x8 weights
    python train.py --games 3000 --fresh               # ignore any existing checkpoint
    python train.py --eval 200                         # evaluate snake_8x8.pt greedily
"""
import argparse
import os
import time

import numpy as np

from snake_env import SnakeEnv, compute_reward, encode_state
from snake_player import Agent


def evaluate(agent, games, seed=1234):
    env = SnakeEnv(agent.rows, agent.cols, seed=seed)
    saved_epsilon, agent.epsilon = agent.epsilon, 0.0
    scores = []
    for _ in range(games):
        env.reset()
        state, done, truncated = encode_state(env.grid), False, False
        while not (done or truncated):
            _, done, truncated = env.step(agent.act(state))
            state = encode_state(env.grid)
        scores.append(env.score)
    agent.epsilon = saved_epsilon
    return np.mean(scores), np.max(scores)


def train(games, fresh, log_every, rows, cols, init_from=None):
    agent = Agent(rows, cols, training=True, load=not fresh, epsilon_decay_episodes=games * 0.6)
    if init_from:
        src = Agent(*init_from, training=False)
        agent.policy_model.load_state_dict(src.policy_model.state_dict())
        agent.target_model.load_state_dict(src.policy_model.state_dict())
        agent.epsilon = 0.2  # already competent: explore a little, not from scratch
        print(f"Initialised weights from {os.path.basename(src.checkpoint_file)}")
    env = SnakeEnv(rows, cols)
    scores = []
    start = time.time()

    for game in range(1, games + 1):
        grid = env.reset()
        state = encode_state(grid)
        while True:
            action = agent.act(state)
            next_grid, done, truncated = env.step(action)
            next_state = encode_state(next_grid)
            reward = compute_reward(grid, next_grid, done)
            agent.remember(state, action, reward, next_state, done)
            grid, state = next_grid, next_state
            if done or truncated:
                break
        if truncated:  # loop cut short: still counts as an episode for epsilon
            agent.end_episode()
        scores.append(env.score)

        if game % log_every == 0:
            recent = scores[-log_every:]
            print(f"game {game:5d}  avg score {np.mean(recent):5.2f}  max {max(recent):2d}  "
                  f"epsilon {agent.epsilon:.3f}  loss {agent.loss_avg or 0:.4f}  "
                  f"{time.time() - start:5.0f}s")

    agent.save(save_buffer=False)
    mean, best = evaluate(agent, 100)
    print(f"Greedy evaluation over 100 games: avg score {mean:.2f}, best {best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=3000)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--init-from", metavar="RxC", help="copy weights from another size, e.g. 8x8")
    parser.add_argument("--eval", type=int, metavar="N", help="evaluate saved model on N games and exit")
    args = parser.parse_args()

    if args.eval:
        mean, best = evaluate(Agent(args.rows, args.cols, training=False), args.eval)
        print(f"Greedy evaluation over {args.eval} games: avg score {mean:.2f}, best {best}")
    else:
        init_from = tuple(int(n) for n in args.init_from.lower().split("x")) if args.init_from else None
        train(args.games, args.fresh, args.log_every, args.rows, args.cols, init_from)
