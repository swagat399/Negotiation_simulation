"""
Action Space

Defines every action an agent can take during a negotiation round,
validates actions against the current state, and resolves their effects.
"""

from config.schemas import (
    Action,
    ActionType,
    Proposal,
    ChannelType,
    AgentPersona,
)


# Actions available per phase of negotiation
EARLY_ROUND_ACTIONS = [
    ActionType.PROPOSE,
    ActionType.COUNTER,
    ActionType.STALL,
]

MID_ROUND_ACTIONS = [
    ActionType.PROPOSE,
    ActionType.COUNTER,
    ActionType.CONCEDE,
    ActionType.PACKAGE,
    ActionType.THREATEN,
    ActionType.BLUFF,
    ActionType.ALLY,
]

LATE_ROUND_ACTIONS = [
    ActionType.PROPOSE,
    ActionType.COUNTER,
    ActionType.CONCEDE,
    ActionType.ACCEPT,
    ActionType.WALK_AWAY,
    ActionType.THREATEN,
    ActionType.PACKAGE,
]


def get_available_actions(
    round_number: int,
    total_rounds: int,
    has_standing_offer: bool,
) -> list[ActionType]:
    progress = round_number / max(total_rounds, 1)

    if progress < 0.3:
        actions = list(EARLY_ROUND_ACTIONS)
    elif progress < 0.7:
        actions = list(MID_ROUND_ACTIONS)
    else:
        actions = list(LATE_ROUND_ACTIONS)

    if not has_standing_offer and ActionType.ACCEPT in actions:
        actions.remove(ActionType.ACCEPT)

    if not has_standing_offer and ActionType.COUNTER in actions:
        actions.remove(ActionType.COUNTER)

    return actions


def validate_action(
    action: Action,
    persona: AgentPersona,
    available_actions: list[ActionType],
    active_proposals: dict[str, float],
) -> tuple[bool, str]:
    if action.action_type not in available_actions:
        return False, f"Action '{action.action_type.value}' not available this round."

    if action.action_type in (ActionType.PROPOSE, ActionType.COUNTER, ActionType.PACKAGE):
        if not action.proposals:
            return False, f"Action '{action.action_type.value}' requires at least one proposal."

    if action.action_type == ActionType.ACCEPT:
        if not active_proposals:
            return False, "Cannot accept — no standing offer on the table."

    if action.action_type == ActionType.THREATEN:
        if not action.target_agent_id:
            return False, "Threats must be directed at a specific agent."

    if action.action_type == ActionType.ALLY:
        if not action.target_agent_id:
            return False, "Coalition proposals must target a specific agent."
        if action.target_agent_id == action.agent_id:
            return False, "Cannot form a coalition with yourself."

    return True, ""


def format_actions_for_prompt(
    available_actions: list[ActionType],
    active_proposals: dict[str, float],
) -> str:
    descriptions = {
        ActionType.PROPOSE: "PROPOSE — Make a new offer on one or more issues.",
        ActionType.COUNTER: "COUNTER — Reject the current offer and propose alternative terms.",
        ActionType.CONCEDE: "CONCEDE — Move your position closer to the other side.",
        ActionType.ACCEPT: "ACCEPT — Accept the current standing offer as-is.",
        ActionType.PACKAGE: "PACKAGE — Link multiple issues into a single trade.",
        ActionType.THREATEN: "THREATEN — Warn another party of consequences. Damages trust.",
        ActionType.BLUFF: "BLUFF — Misrepresent your constraints. Risky if caught.",
        ActionType.STALL: "STALL — Delay without making a move.",
        ActionType.ALLY: "ALLY — Propose a coalition with another party.",
        ActionType.WALK_AWAY: "WALK_AWAY — Leave the negotiation. Fall back to your BATNA.",
    }

    lines = ["YOUR AVAILABLE ACTIONS THIS ROUND:"]
    for action in available_actions:
        lines.append(f"  - {descriptions.get(action, action.value)}")

    if active_proposals:
        lines.append("\nCURRENT STANDING OFFERS:")
        for issue_id, value in active_proposals.items():
            lines.append(f"  - {issue_id}: {value}")

    return "\n".join(lines)


def parse_llm_action(
    raw: dict,
    agent_id: str,
    valid_issue_ids: list[str] = None,
) -> Action:
    """
    Parse the LLM's JSON response into a validated Action object.
    Filters out proposals with invalid issue IDs or non-numeric values.

    Args:
        raw: Parsed JSON from the LLM
        agent_id: The agent making this action
        valid_issue_ids: List of allowed issue IDs. If provided, proposals
                         with unknown IDs are silently dropped.
    """
    # Parse action type
    action_type_str = raw.get("action_type", "stall")
    try:
        action_type = ActionType(action_type_str)
    except ValueError:
        action_type = ActionType.STALL

    # Parse proposals
    proposals = []
    for p in raw.get("proposals", []):
        if not isinstance(p, dict) or "issue_id" not in p:
            continue

        # Reject invalid issue IDs
        if valid_issue_ids and p["issue_id"] not in valid_issue_ids:
            print(f"      Dropped invalid issue_id: {p['issue_id']} (valid: {valid_issue_ids})")
            continue

        # Handle non-numeric values
        raw_value = p.get("proposed_value", 0)
        try:
            value = float(raw_value)
        except (ValueError, TypeError):
            continue

        proposals.append(
            Proposal(
                issue_id=p["issue_id"],
                proposed_value=value,
                rationale=p.get("rationale", ""),
            )
        )

    return Action(
        agent_id=agent_id,
        action_type=action_type,
        channel=ChannelType.MAIN_TABLE,
        target_agent_id=raw.get("target_agent_id"),
        proposals=proposals,
        message=raw.get("message", ""),
        reasoning=raw.get("reasoning", ""),
    )