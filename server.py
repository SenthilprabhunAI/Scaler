from fastapi import FastAPI

from environment import TicketTriageEnv
from models import (
    TicketAction,
    ResetResponse,
    StepResponse,
    StateResponse,
)

app = FastAPI(
    title="IT Ticket Triage OpenEnv",
    version="0.1.0",
    description=(
        "An OpenEnv-compliant RL environment where agents learn to triage, "
        "route, and respond to IT support tickets with dense rewards."
    ),
)

_env = TicketTriageEnv()


@app.get("/")
async def health() -> dict:
    """
    Simple health check endpoint used by infrastructure and HF Spaces.
    """
    return {"status": "ok"}


@app.post("/reset", response_model=ResetResponse)
async def reset() -> ResetResponse:
    """
    Reset the environment to start a new episode.

    Returns the initial observation for a randomly sampled task.
    """
    obs = _env.reset()
    return ResetResponse(observation=obs)


@app.post("/step", response_model=StepResponse)
async def step(action: TicketAction) -> StepResponse:
    """
    Apply an action, run the task grader, and return the new observation.

    Since this environment is single-step, done=True after the first action.
    """
    obs, reward, done = _env.step(action)
    return StepResponse(observation=obs, reward=reward, done=done)


@app.get("/state", response_model=StateResponse)
async def state() -> StateResponse:
    """
    Return a snapshot of the internal environment state.
    """
    s = _env.state()
    return StateResponse(state=s)