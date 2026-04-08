from typing import Optional

from pydantic import BaseModel, Field


class TicketAction(BaseModel):
    """
    Action model for the environment.

    The agent sends a single natural-language response that contains:
    - A priority classification.
    - A routing team.
    - A short reply to the end user.
    """
    response: str = Field(
        ..., description="Full natural-language response produced by the agent."
    )


class TicketObservation(BaseModel):
    """
    Observation presented to the agent.

    Includes the ticket details and, after a step, grader feedback and reward.
    """
    task_id: str = Field(..., description="Identifier for the current task instance.")
    task_description: str = Field(
        ..., description="High-level description of the triage objective."
    )
    ticket_subject: str = Field(..., description="Email/ticket subject.")
    ticket_body: str = Field(..., description="Full ticket body/content.")
    required_format: str = Field(
        ..., description="Instructions on how the agent should format its response."
    )
    feedback: Optional[str] = Field(
        default=None,
        description="Grader feedback after an action is taken, None before first step.",
    )
    done: bool = Field(
        ..., description="Whether the episode has terminated after the last step."
    )
    reward: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Dense reward for the last step, in [0.0, 1.0].",
    )


class EnvState(BaseModel):
    """
    Serializable snapshot of environment state, for /state endpoint.
    """
    task_id: Optional[str] = Field(
        default=None, description="Current task id, or None if no episode is active."
    )
    difficulty: Optional[str] = Field(
        default=None, description="Difficulty level of the current task."
    )
    step_count: int = Field(
        ..., description="Number of steps taken in the current episode."
    )
    last_reward: float = Field(
        ..., description="Reward obtained on the last step (0.0–1.0)."
    )
    done: bool = Field(..., description="Whether the current episode is done.")
    last_action: Optional[str] = Field(
        default=None,
        description="Last agent response text, if any.",
    )
    last_feedback: Optional[str] = Field(
        default=None,
        description="Last grader feedback string, if any.",
    )


class ResetResponse(BaseModel):
    """
    Response schema for /reset.
    """
    observation: TicketObservation = Field(
        ..., description="Initial observation for the new episode."
    )


class StepResponse(BaseModel):
    """
    Response schema for /step.
    """
    observation: TicketObservation = Field(
        ..., description="Observation after applying the action."
    )
    reward: float = Field(
        ..., ge=0.0, le=1.0, description="Reward from this step, in [0.0, 1.0]."
    )
    done: bool = Field(
        ..., description="Whether the episode terminated after this step."
    )


class StateResponse(BaseModel):
    """
    Response schema for /state.
    """
    state: EnvState = Field(..., description="Current environment state.")