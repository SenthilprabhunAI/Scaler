# IT Ticket Triage OpenEnv Environment

An OpenEnv-compliant reinforcement learning environment where agents learn to **prioritize, route, and respond to real-world IT support tickets** using natural language actions.

This environment is designed for the Meta × PyTorch × Scaler OpenEnv Hackathon and follows the standard pattern of a FastAPI server exposing `reset()`, `step()`, and `state()` endpoints, wrapped by a Docker container for deployment to Hugging Face Spaces.

---

## 1. Real-world use case

Modern IT service desks receive hundreds of support tickets each day, ranging from simple password resets to production incidents in critical systems. Correctly **triaging** these tickets (setting priority and routing to the right team) while also providing a **helpful user response** is crucial for minimizing downtime and improving user satisfaction.

This environment simulates that workflow:

- Each episode presents a real-world style IT support ticket.
- The agent must:
  - Assign a priority (Low / Medium / High).
  - Route the ticket to the most appropriate team.
  - Draft a short, polite reply to the user.
- A deterministic grader provides **dense rewards (0.0–1.0)** to capture partial progress.

---

## 2. Action space

Actions are represented by the `TicketAction` Pydantic model:

```python
class TicketAction(BaseModel):
    response: str
```

The `response` must be a **single natural-language message** that follows this structure:

```text
Priority: <Low|Medium|High>
Team: <owning team name>
Reply: <short email-style response>
```

Examples:

```text
Priority: High
Team: IT Service Desk
Reply: Hi Ravi, we'll reset your email password and send you a temporary one shortly.
```

Agents are free to use any wording as long as they preserve the three-line structure and clearly label the priority and team.

---

## 3. Observation space

Observations are represented by the `TicketObservation` Pydantic model:

```python
class TicketObservation(BaseModel):
    task_id: str
    task_description: str
    ticket_subject: str
    ticket_body: str
    required_format: str
    feedback: Optional[str]
    done: bool
    reward: float
```

Semantics:

- `task_id`: Unique identifier for the current task (e.g. `"easy_password_reset"`).
- `task_description`: Natural-language description of what the agent should achieve.
- `ticket_subject`: Subject line of the incoming ticket/email.
- `ticket_body`: Full textual content of the ticket.
- `required_format`: Reminder describing how the agent should structure its response.
- `feedback`: After an action, contains a detailed explanation from the grader.
- `done`: Whether the episode has terminated.
- `reward`: Reward from the last step, in `[0.0, 1.0]`.

State snapshots are exposed via `EnvState` and returned from the `/state` endpoint.

---

## 4. Tasks and difficulty levels

All tasks live in `tasks.py` as `SupportTask` instances, each with its own deterministic `grade()` method that returns a dense reward and feedback.

Current curriculum:

1. **Easy – Password reset**
   - `task_id`: `easy_password_reset`
   - Scenario: User cannot log into corporate email and requests a password reset.
   - Expected priority: **High** (blocks communication).
   - Expected team: **IT Service Desk**.

2. **Medium – VPN connectivity issue**
   - `task_id`: `medium_vpn_issue`
   - Scenario: Remote engineer’s VPN drops frequently, impacting productivity.
   - Expected priority: **Medium**.
   - Expected team: **Network Operations**.

3. **Hard – Production database latency**
   - `task_id`: `hard_prod_db_latency`
   - Scenario: Production checkout API latency spike due to database slowness.
   - Expected priority: **High** (customer-impacting).
   - Expected team: **SRE**.

Each `SupportTask` implements:

```python
def grade(self, agent_response: str) -> Tuple[float, str]:
    ...
```

The reward has three components:

- Priority correctness: **0.0–0.4**
- Team correctness: **0.0–0.3**
- Reply structure & helpfulness: **0.0–0.3**

The final reward is clipped to `[0.0, 1.0]`, ensuring partial credit for partially correct answers.

---

## 5. Reward design

The grader in `tasks.py` enforces:

- **Priority accuracy**:
  - Full credit if the expected priority string appears.
  - Partial credit if reasonable synonyms (e.g. “urgent”, “critical”) appear.
- **Routing team accuracy**:
  - Full credit if the correct team name appears.
  - Partial credit if there is at least an explicit team assignment.
- **Reply structure & helpfulness**:
  - More lines and polite wording yield higher scores.
  - Encourages concise, structured, and user-friendly communication.

This dense reward helps RL agents improve gradually instead of being limited to binary success/failure signals.

---

## 6. API endpoints

The FastAPI server (in `server.py`) exposes the standard OpenEnv HTTP contract:

- `GET /`
  - Health check, returns `{"status": "ok"}`.

- `POST /reset`
  - Returns `ResetResponse` with the initial `TicketObservation`.
  - Samples one task from the curriculum.

- `POST /step`
  - Input: `TicketAction` JSON.
  - Output: `StepResponse` with `observation`, `reward`, and `done`.
  - Single-step environment: `done` will be `true` after the first call.

- `GET /state`
  - Returns `StateResponse` containing an `EnvState` snapshot.

These endpoints are designed to be consumed by the OpenEnv client or any custom HTTP-based RL loop.

---

## 7. Baseline inference script

`inference.py` implements a simple baseline agent that:

1. Reads the following **mandatory environment variables**:
   - `API_BASE_URL` — OpenAI-compatible LLM API base URL.
   - `MODEL_NAME` — Model identifier to use for inference.
   - `HF_TOKEN` — API key (e.g., Hugging Face token).

2. Initializes the OpenAI client exactly as required:

```python
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["API_BASE_URL"],
    api_key=os.environ["HF_TOKEN"],
)
model = os.environ["MODEL_NAME"]
```

3. Interacts with the environment:

   - Calls `POST /reset` to start an episode.
   - Calls the LLM with the ticket description to generate a `TicketAction.response`.
   - Calls `POST /step` once to obtain reward and feedback.
   - Prints logs in the **strictly required** format:

```text
[START] {"task_id": "...", "task_description": "..."}
[STEP] {"step": 1, "action": "...", "observation": "...", "reward": 0.0, "done": false}
...
[END] {"task_id": "...", "total_reward": 0.75, "steps": 3, "success": true}
```

No extra fields or log prefixes are printed, ensuring compatibility with automated evaluation.

---

## 8. Local setup and usage

### 8.1. Install dependencies

From the `Scaler/` directory:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 8.2. Run the FastAPI server locally

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

The health check will be available at `http://127.0.0.1:8000/`.

### 8.3. Set LLM environment variables

```bash
export API_BASE_URL="https://api.openai-compatible.endpoint"
export MODEL_NAME="your-model-name"
export HF_TOKEN="your-hf-or-api-token"
# Optional: point inference to your local env server
export ENV_BASE_URL="http://127.0.0.1:8000"
```

### 8.4. Run the baseline agent

In a separate terminal (with the same virtualenv and env vars):

```bash
python inference.py
```

You should see structured `[START]`, `[STEP]`, and `[END]` logs for each episode.

---

## 9. Docker usage

### 9.1. Build the Docker image

From the `Scaler/` directory:

```bash
docker build -t it-ticket-triage-env:latest .
```

### 9.2. Run the container

```bash
docker run -p 8000:8000 it-ticket-triage-env:latest
```

The environment server will now be accessible at `http://127.0.0.1:8000`.

You can set `ENV_BASE_URL="http://host.docker.internal:8000"` (or the appropriate host) and run `inference.py` from outside the container.

---

## 10. Hugging Face Spaces deployment

1. **Log in** to Hugging Face:

   ```bash
   huggingface-cli login
   ```

2. **Push the environment** using the OpenEnv CLI:

   From the `Scaler/` directory (where `openenv.yaml` is located):

   ```bash
   openenv push --repo-id <my-username>/my-env
   ```

   This will:

   - Validate that the directory is an OpenEnv environment (checks for `openenv.yaml`).
   - Build a Docker image using the provided `Dockerfile`.
   - Deploy it as a Hugging Face Space backed by the container.

3. Once deployed, the Space URL (e.g. `https://<my-username>-my-env.hf.space`) becomes the base URL for the environment’s HTTP API. You can then run `inference.py` from anywhere by pointing `ENV_BASE_URL` to that URL.

---

## 11. Pre-submission checklist

- ✅ FastAPI server exposes `/`, `/reset`, `/step`, `/state` and returns HTTP 200 on health.
- ✅ `reset()` and `step()` are fully typed with Pydantic models.
- ✅ `openenv.yaml` manifest is present and references the correct models and server.
- ✅ `Dockerfile` builds and runs the FastAPI server on port 8000.
- ✅ `inference.py` uses `API_BASE_URL`, `MODEL_NAME`, and `HF_TOKEN` exactly as required.
- ✅ All three tasks (easy/medium/hard) have dense graders returning scores in `[0.0, 1.0]`.
- ✅ README documents the environment, action/observation spaces, tasks, and deployment steps.