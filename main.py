import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from snake_player import Agent

app = FastAPI()
# Board size: SNAKE_ROWS / SNAKE_COLS (default 8x8). Loads snake_<rows>x<cols>.pt.
# The Rails frontend reads the size from /snakes/config, so this is the only place to set it.
ROWS = int(os.environ.get("SNAKE_ROWS", 8))
COLS = int(os.environ.get("SNAKE_COLS", ROWS))
# SNAKE_TRAIN=0 serves the trained model greedily (no exploration, no learning).
agent = Agent(ROWS, COLS, training=os.environ.get("SNAKE_TRAIN", "1") != "0")


def check_grid(*grids):
    for grid in grids:
        try:
            agent.check_grid(grid)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))


class SnakeBoard(BaseModel):
    grid: List[List[int]]


class GameFeedback(BaseModel):
    previous_grid: List[List[int]]
    current_grid: List[List[int]]
    # The agent computes its own reward from the grids (see snake_env.compute_reward)
    # so live play matches offline training; the frontend's value is only logged.
    reward: Optional[float] = None
    game_over: bool
    move: int


class ConfigResponse(BaseModel):
    rows: int
    cols: int
    model: str
    training: bool


class NextMoveResponse(BaseModel):
    direction: int


class StatsResponse(BaseModel):
    games: int
    loss_avg: float
    epsilon: float
    history: int


@app.get("/")
def root_path():
    return "ok"


@app.get("/snakes/config", response_model=ConfigResponse, summary='Board size the agent plays on')
def get_config():
    return {
        "rows": agent.rows,
        "cols": agent.cols,
        "model": os.path.basename(agent.checkpoint_file),
        "training": agent.training,
    }


@app.post("/snakes/next-move",
          response_model=NextMoveResponse,
          summary='Predict the next move',
          description='Accept the current state and predict the next move for the snake')
def get_move(current_state: SnakeBoard):
    check_grid(current_state.grid)
    action = agent.predict(current_state.grid)
    return {"direction": action + 1}  # frontend uses 1,2,3,4 as moves


@app.post("/snakes/feedback")
def feedback(feedback_data: GameFeedback):
    check_grid(feedback_data.previous_grid, feedback_data.current_grid)
    reward = agent.feedback(
        feedback_data.previous_grid,
        feedback_data.move - 1,
        feedback_data.current_grid,
        feedback_data.game_over,
    )
    return {"reward": reward}


@app.get("/snakes/stats", response_model=StatsResponse, summary='Game stats')
def get_stats():
    return {
        'games': agent.games,
        'loss_avg': agent.loss_avg or 1000000,
        'epsilon': agent.epsilon,
        'history': agent.moves
    }
