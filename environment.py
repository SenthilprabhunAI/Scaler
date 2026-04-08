import random
from typing import Optional, Tuple

from models import (
    TicketAction,
    TicketObservation,
    EnvState,
)
from tasks import TASKS, SupportTask


class TicketTriageEnv:
    """
    IT ticket triage and response environment.

    Episodes:
    - reset(): sample a task (easy/medium/hard) and return the ticket to handle.
    - step(action): agent submits a natural-language response including priority,
      routing team, and a brief reply to the user.
    - The grader for the current task returns a dense reward in [0.0, 1.0] and feedback.
    - Episodes are single-step bandits (done=True after one step).
    """

    def __init__(self) -> None:
        self.tasks = TASKS
        self.current_task: Optional[SupportTask] = None
        self.done: bool = True
        self.step_count: int = 0
        self.last_reward: float = 0.0
        self.last_action: Optional[str] = None
        self.last_feedback: Optional[str] = None

    def _required_action_format(self) -> str:
        return (
            "Respond in clear English and include three explicit lines:\n"
            "1) Priority: <Low|Medium|High>\n"
            "2) Team: <owning team name>\n"
            "3) Reply: <short email-style response to the user>"
        )

    def reset(self) -> TicketObservation:
        """
        Start a new episode by sampling a task from the curriculum.
        """
        self.current_task = random.choice(self.tasks)
        self.done = False
        self.step_count = 0
        self.last_reward = 0.0
        self.last_action = None
        self.last_feedback = None

        assert self.current_task is not None

        return TicketObservation(
            task_id=self.current_task.task_id,
            task_description=self.current_task.description,
            ticket_subject=self.current_task.ticket_subject,
            ticket_body=self.current_task.ticket_body,
            required_format=self._required_action_format(),
            feedback=None,
            done=False,
            reward=0.0,
        )

    def step(self, action: TicketAction) -> Tuple[TicketObservation, float, bool]:
        """
        Apply an action and return (observation, reward, done).

        This environment uses a single-step episode:
        - First action triggers grading.
        - Episode terminates immediately with done=True.
        """
        if self.current_task is None or self.done:
            raise RuntimeError("Environment is not ready. Call reset() before step().")

        self.step_count += 1
        self.last_action = action.response

        reward, feedback = self.current_task.grade(action.response)
        self.last_reward = reward
        self.last_feedback = feedback
        self.done = True

        obs = TicketObservation(
            task_id=self.current_task.task_id,
            task_description=self.current_task.description,
            ticket_subject=self.current_task.ticket_subject,
            ticket_body=self.current_task.ticket_body,
            required_format=self._required_action_format(),
            feedback=feedback,
            done=True,
            reward=reward,
        )
        return obs, reward, True

    def state(self) -> EnvState:
        """
        Return a serializable snapshot of the environment state.
        """
        if self.current_task is None:
            return EnvState(
                task_id=None,
                difficulty=None,
                step_count=self.step_count,
                last_reward=self.last_reward,
                done=self.done,
                last_action=self.last_action,
                last_feedback=self.last_feedback,
            )

        return EnvState(
            task_id=self.current_task.task_id,
            difficulty=self.current_task.difficulty,
            step_count=self.step_count,
            last_reward=self.last_reward,
            done=self.done,
            last_action=self.last_action,
            last_feedback=self.last_feedback,
        )