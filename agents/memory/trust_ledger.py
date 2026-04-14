"""
Trust Ledger

Tracks trust between this agent and every other agent.
Trust is earned by keeping promises, being consistent, and showing fairness.
Trust is destroyed by lying, threatening, bluffing (if caught), and breaking commitments.

Trust directly affects concession willingness:
- High trust → more willing to make concessions (they'll reciprocate)
- Low trust → guard every concession (they'll exploit you)
"""

from dataclasses import dataclass, field


@dataclass
class TrustRecord:
    """Trust relationship with one other agent."""
    agent_id: str
    agent_name: str
    score: float = 0.5          # 0=zero trust, 1=complete trust
    events: list[str] = field(default_factory=list)  # trust-changing events


# How much each event type changes trust
TRUST_IMPACTS = {
    "kept_promise": 0.10,       # they did what they said
    "reciprocated": 0.08,       # they matched my concession
    "fair_proposal": 0.05,      # their offer seems reasonable
    "transparent": 0.06,        # they shared information honestly
    "broke_promise": -0.15,     # they went back on their word
    "caught_bluffing": -0.20,   # they lied about constraints/BATNA
    "threatened": -0.10,        # they threatened me
    "exploited_concession": -0.12,  # I conceded, they pocketed it without reciprocating
    "stalled": -0.05,           # they wasted time
    "walked_away_returned": -0.08,  # they walked away then came back (manipulative)
}


class TrustLedger:
    """
    Manages trust scores between this agent and all others.
    """

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.records: dict[str, TrustRecord] = {}

    def initialize(self, other_id: str, other_name: str, initial_trust: float = 0.5):
        """Set up a trust record with another agent."""
        self.records[other_id] = TrustRecord(
            agent_id=other_id,
            agent_name=other_name,
            score=max(0.0, min(1.0, initial_trust)),
        )

    def record_event(self, other_id: str, event_type: str, description: str = ""):
        """
        Record a trust-affecting event.

        Args:
            other_id: The other agent's ID
            event_type: Key from TRUST_IMPACTS
            description: Human-readable description of what happened
        """
        if other_id not in self.records:
            return

        record = self.records[other_id]
        delta = TRUST_IMPACTS.get(event_type, 0.0)
        record.score = round(max(0.0, min(1.0, record.score + delta)), 2)

        event_log = f"{event_type}: {description}" if description else event_type
        record.events.append(event_log)

    def get_trust(self, other_id: str) -> float:
        """Get current trust score for another agent."""
        if other_id in self.records:
            return self.records[other_id].score
        return 0.5  # default neutral

    def get_all_trust(self) -> dict[str, float]:
        """Get trust scores for all agents."""
        return {r.agent_id: r.score for r in self.records.values()}

    def get_concession_modifier(self, other_id: str) -> float:
        """
        How much trust affects willingness to concede to this agent.

        Returns:
            Float from -0.3 to +0.3
            Positive = more willing to concede
            Negative = less willing to concede
        """
        trust = self.get_trust(other_id)
        # Map 0-1 trust to -0.3 to +0.3 modifier
        return round((trust - 0.5) * 0.6, 2)

    def format_for_prompt(self) -> str:
        """
        Format trust levels for the agent's LLM call.
        """
        if not self.records:
            return "You haven't built trust or distrust with anyone yet."

        lines = ["YOUR TRUST LEVELS:"]
        for record in self.records.values():
            # Translate score to human description
            if record.score >= 0.8:
                desc = "You trust them strongly"
            elif record.score >= 0.6:
                desc = "You somewhat trust them"
            elif record.score >= 0.4:
                desc = "You're neutral"
            elif record.score >= 0.2:
                desc = "You're wary of them"
            else:
                desc = "You deeply distrust them"

            lines.append(f"  {record.agent_name}: {record.score:.1f}/1.0 — {desc}")

            # Include recent trust events
            if record.events:
                recent = record.events[-2:]
                for event in recent:
                    lines.append(f"    ↳ {event}")

        return "\n".join(lines)