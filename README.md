# README

* Install python version 3.9.x
* Install requirements `pip install -r requirements.txt`

## Board size

The agent owns the board size. Rails asks for it at `GET /snakes/config` when the game
page loads, so set it only here. Each size has its own model file, `snake_<rows>x<cols>.pt`,
and its own replay buffer, `replay_buffer_<rows>x<cols>.npz`.

## Train offline (recommended)

The browser plays one move per second, which is far too slow to train a model from
scratch. `snake_env.py` contains a Python copy of the frontend's game rules, so you
can train at full speed:

```
python train.py --games 3000 --fresh                  # 8x8 from scratch -> snake_8x8.pt
python train.py --rows 12 --cols 12 --games 3000      # 12x12 -> snake_12x12.pt
python train.py --rows 12 --cols 12 --init-from 8x8   # start 12x12 from the 8x8 weights
python train.py --rows 12 --cols 12 --eval 200        # evaluate snake_12x12.pt greedily
```

## Serve the model

```
SNAKE_ROWS=12 SNAKE_COLS=12 SNAKE_TRAIN=0 fastapi dev main.py   # play with snake_12x12.pt, no learning
SNAKE_ROWS=12 fastapi dev main.py                               # SNAKE_COLS defaults to SNAKE_ROWS
fastapi dev main.py                                             # 8x8, keeps learning online
```

* Without `SNAKE_ROWS`/`SNAKE_COLS` the board is 8x8. If the model file for the chosen size
  doesn't exist yet, the agent starts untrained.
* With training on (the default), the checkpoint and replay buffer are saved every 20 games.
* Grids of any other size are rejected with HTTP 422.
* Restart the server after training offline, then reload the Rails page.

## How the agent works

* State: 13 features computed from the grid (danger in each direction, food direction,
  reachable free space after each move, snake length), see `snake_env.encode_state`.
* Reward: computed by the agent from the grids (`snake_env.compute_reward`): +10 food,
  -10 death, +1/-1 for moving closer to/farther from food. The reward sent by the
  frontend is ignored so online and offline training are identical.
* Algorithm: Double DQN with a target network, Huber loss and gradient clipping.

This application has a frontend application https://github.com/deepakkumarnd/snake_player_app
Run the frontend application in order to test this agent.
