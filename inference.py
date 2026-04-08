import json
import os
from typing import Dict, Any

import requests
from openai import OpenAI


# --- Mandatory environment variables for LLM access ---
API_BASE_URL = os.environ["API_BASE_URL"]
MODEL_NAME = os.environ["MODEL_NAME"]
HF_TOKEN = os.environ["HF_TOKEN"]

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# Base URL of the running environment server
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://127.0.0.1:8000")


def call_llm_for_action(observation: Dict[str, Any]) -> str:
    """
    Use the LLM to generate a triage + response action for the current ticket.

    The returned string is sent directly as TicketAction.response.
    """
    system_prompt = (
        "You are an IT support triage assistant. Your job is to classify incoming "
        "tickets by priority, route them to the correct team, and write a short, "
        "polite reply to the user.\n\n"
        "Always follow this exact three-line format:\n"
        "Priority: <Low|Medium|High>\n"
        "Team: <owning team name>\n"
        "Reply: <short email-style response>\n"
    )

    user_prompt = (
        f"Task description: {observation['task_description']}\n\n"
        f"Ticket subject: {observation['ticket_subject']}\n\n"
        f"Ticket body:\n{observation['ticket_body']}\n\n"
        "Decide the appropriate priority and routing team, then reply to the user. "
        "Make sure your output strictly follows the required three-line format."
    )

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_completion_tokens=256,
    )
    message = completion.choices[0].message
    content = (message.content or "").strip()
    return content


def main() -> None:
    """
    Baseline inference loop for the three built-in tasks.

    - For each task/episode, call /reset once.
    - Use the LLM to propose a single action.
    - Call /step once (single-step episode) and log rewards.
    - Print logs strictly in the required [START]/[STEP]/[END] JSON format.
    """
    # For this environment we simply run three episodes in sequence.
    num_episodes = int(os.getenv("NUM_EPISODES", "3"))

    for _ in range(num_episodes):
        # --- Reset environment and get initial observation ---
        reset_resp = requests.post(f"{ENV_BASE_URL}/reset", timeout=30)
        reset_resp.raise_for_status()
        reset_payload = reset_resp.json()
        observation = reset_payload["observation"]

        task_id = observation["task_id"]
        task_description = observation["task_description"]

        # [START] log
        start_log = {
            "task_id": task_id,
            "task_description": task_description,
        }
        print("[START] " + json.dumps(start_log, ensure_ascii=False))

        step_index = 1
        total_reward = 0.0
        done = False

        while not done:
            # --- Agent proposes an action using the LLM ---
            action_text = call_llm_for_action(observation)

            # Call /step on the environment
            step_payload = {"response": action_text}
            step_resp = requests.post(
                f"{ENV_BASE_URL}/step", json=step_payload, timeout=60
            )
            step_resp.raise_for_status()
            step_data = step_resp.json()

            observation = step_data["observation"]
            reward = float(step_data["reward"])
            done = bool(step_data["done"])
            total_reward += reward

            # For logging, we surface the grader feedback as the observation string.
            observation_text = observation.get("feedback") or ""

            # [STEP] log
            step_log = {
                "step": step_index,
                "action": action_text,
                "observation": observation_text,
                "reward": reward,
                "done": done,
            }
            print("[STEP] " + json.dumps(step_log, ensure_ascii=False))

            step_index += 1

            # Single-step environment, but keep the loop generic.
            if done:
                break

        # [END] log
        end_log = {
            "task_id": task_id,
            "total_reward": total_reward,
            "steps": step_index - 1,
            "success": total_reward >= 0.7,
        }
        print("[END] " + json.dumps(end_log, ensure_ascii=False))


if __name__ == "__main__":
    main()