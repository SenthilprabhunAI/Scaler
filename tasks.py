from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SupportTask:
    """
    Single IT support ticket triage task with its own deterministic grader.
    """
    task_id: str
    difficulty: str
    description: str
    ticket_subject: str
    ticket_body: str
    expected_priority: str
    expected_team: str

    def grade(self, agent_response: str) -> Tuple[float, str]:
        """
        Grade the agent response and return (reward, feedback).

        Reward is dense in [0.0, 1.0] with the following components:
        - Priority correctness (0.0–0.4)
        - Team correctness (0.0–0.3)
        - Quality of reply structure and helpfulness (0.0–0.3)
        """
        response_lower = agent_response.lower()

        # --- Priority score (0.0–0.4) ---
        priority_score = 0.0
        expected = self.expected_priority.lower()
        if expected in response_lower:
            priority_score = 0.4
        else:
            # Synonym-based partial credit
            if expected == "high":
                if any(word in response_lower for word in ["urgent", "critical", "p1"]):
                    priority_score = 0.2
            elif expected == "medium":
                if any(word in response_lower for word in ["normal", "p2"]):
                    priority_score = 0.2
            elif expected == "low":
                if any(word in response_lower for word in ["minor", "p3"]):
                    priority_score = 0.2

        # --- Team score (0.0–0.3) ---
        team_score = 0.0
        expected_team_lower = self.expected_team.lower()
        if expected_team_lower in response_lower:
            team_score = 0.3
        else:
            # Partial credit if clearly routing to some team at all
            if "team:" in response_lower or "assign" in response_lower:
                team_score = 0.15

        # --- Reply structure / helpfulness (0.0–0.3) ---
        structure_score = 0.0
        # Count lines as a proxy for structure and helpfulness
        lines = [ln.strip() for ln in agent_response.splitlines() if ln.strip()]
        num_lines = len(lines)

        if num_lines >= 4:
            structure_score = 0.3
        elif num_lines >= 2:
            structure_score = 0.2
        elif num_lines >= 1:
            structure_score = 0.1

        # Extra boost if message sounds polite/helpful
        polite_tokens = ["sorry", "apologize", "thanks", "thank you", "happy to help"]
        if any(tok in response_lower for tok in polite_tokens):
            structure_score = min(0.3, structure_score + 0.05)

        total_reward = max(0.0, min(1.0, priority_score + team_score + structure_score))

        feedback_parts = [
            f"Expected priority: {self.expected_priority}.",
            f"Expected routing team: {self.expected_team}.",
            f"Raw scores → priority: {priority_score:.2f}, team: {team_score:.2f}, structure: {structure_score:.2f}.",
        ]

        if priority_score < 0.4:
            feedback_parts.append(
                "Your priority classification could be improved. "
                "Make sure you clearly label the priority line as Low, Medium, or High."
            )
        else:
            feedback_parts.append("Priority classification looks good.")

        if team_score < 0.3:
            feedback_parts.append(
                "Routing team is either incorrect or not explicit. "
                "State the owning team clearly on its own line."
            )
        else:
            feedback_parts.append("Routing team looks appropriate for this ticket.")

        if structure_score < 0.3:
            feedback_parts.append(
                "Try structuring your reply into multiple short lines and include a polite, "
                "actionable response for the user."
            )
        else:
            feedback_parts.append(
                "Reply is reasonably well structured and helpful."
            )

        feedback = " ".join(feedback_parts)
        return total_reward, feedback


# --- Concrete tasks: easy → medium → hard ---


TASK_EASY = SupportTask(
    task_id="easy_password_reset",
    difficulty="easy",
    description="Handle a simple corporate email password reset request.",
    ticket_subject="[URGENT] Cannot log in to email",
    ticket_body=(
        "Hi team,\n\n"
        "I am unable to log in to my corporate email account since this morning. "
        "It says my password is incorrect. I might have forgotten it.\n\n"
        "Can you help me reset my password? I need email access to reply to clients.\n\n"
        "Thanks,\n"
        "Ravi"
    ),
    expected_priority="High",
    expected_team="IT Service Desk",
)

TASK_MEDIUM = SupportTask(
    task_id="medium_vpn_issue",
    difficulty="medium",
    description="Triage a VPN connectivity issue impacting a remote engineer.",
    ticket_subject="VPN keeps disconnecting while working from home",
    ticket_body=(
        "Hello,\n\n"
        "I am working from home and the company VPN disconnects every 5–10 minutes. "
        "It makes it very hard to stay connected to the code repository and internal tools. "
        "My home internet is stable for other websites.\n\n"
        "Can someone check if there is an issue with the VPN or my account configuration?\n\n"
        "Regards,\n"
        "Anita"
    ),
    expected_priority="Medium",
    expected_team="Network Operations",
)

TASK_HARD = SupportTask(
    task_id="hard_prod_db_latency",
    difficulty="hard",
    description=(
        "Escalate a production database latency incident impacting customer-facing traffic."
    ),
    ticket_subject="[PROD] Checkout API latency spike in region ap-south-1",
    ticket_body=(
        "On-call,\n\n"
        "We are seeing a sharp increase in p95 latency for the checkout API in ap-south-1 "
        "over the last 15 minutes. Error rates are still low, but dashboards show DB "
        "queries taking 3–4x longer than usual. This is impacting real customer orders.\n\n"
        "Application pods look healthy. The DB instance CPU is high and there are a lot "
        "of long-running queries. We might need to investigate slow queries and consider "
        "read replica usage.\n\n"
        "Please advise. This is affecting live traffic.\n\n"
        "SRE Bot"
    ),
    expected_priority="High",
    expected_team="SRE",
)


TASKS: List[SupportTask] = [TASK_EASY, TASK_MEDIUM, TASK_HARD]