"""
Semantic Memory

Learned patterns and beliefs about other agents, built up over rounds.
Unlike episodic memory (what happened), this is what the agent BELIEVES
about others (e.g., "Bob always anchors high then concedes 15%").

Updated via LLM reflection after each round.
"""

from dataclasses import dataclass, field


@dataclass
class AgentBelief:
    """What this agent believes about another agent."""
    agent_id: str
    agent_name: str
    observations: list[str] = field(default_factory=list)  # raw observations
    patterns: list[str] = field(default_factory=list)       # inferred patterns
    predicted_style: str = "unknown"                         # competing/collaborating/etc
    reliability: float = 0.5                                 # do they keep promises?
    threat_level: float = 0.3                                # how dangerous are they?


class SemanticMemory:
    """
    Stores learned beliefs about other agents.
    Updated after each round by reflecting on what happened.
    """

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.beliefs: dict[str, AgentBelief] = {}  # keyed by other agent's ID

    def add_observation(self, about_agent_id: str, about_agent_name: str, observation: str):
        """Record a new observation about another agent."""
        if about_agent_id not in self.beliefs:
            self.beliefs[about_agent_id] = AgentBelief(
                agent_id=about_agent_id,
                agent_name=about_agent_name,
            )
        self.beliefs[about_agent_id].observations.append(observation)

    def add_pattern(self, about_agent_id: str, pattern: str):
        """Record a learned pattern about another agent."""
        if about_agent_id in self.beliefs:
            # Avoid duplicates
            if pattern not in self.beliefs[about_agent_id].patterns:
                self.beliefs[about_agent_id].patterns.append(pattern)

    def update_assessment(
        self,
        about_agent_id: str,
        predicted_style: str | None = None,
        reliability: float | None = None,
        threat_level: float | None = None,
    ):
        """Update overall assessment of another agent."""
        if about_agent_id not in self.beliefs:
            return

        belief = self.beliefs[about_agent_id]
        if predicted_style is not None:
            belief.predicted_style = predicted_style
        if reliability is not None:
            belief.reliability = max(0.0, min(1.0, reliability))
        if threat_level is not None:
            belief.threat_level = max(0.0, min(1.0, threat_level))

    def get_belief(self, about_agent_id: str) -> AgentBelief | None:
        """Get beliefs about a specific agent."""
        return self.beliefs.get(about_agent_id)

    def format_for_prompt(self) -> str:
        """
        Format all beliefs as context for the agent's LLM call.
        Gives the agent a mental model of who they're dealing with.
        """
        if not self.beliefs:
            return "You haven't formed strong impressions of the other parties yet."

        lines = ["WHAT YOU BELIEVE ABOUT OTHERS:"]

        for belief in self.beliefs.values():
            lines.append(f"\n{belief.agent_name}:")
            lines.append(f"  Style: {belief.predicted_style}")
            lines.append(f"  Reliability: {belief.reliability:.1f}/1.0")
            lines.append(f"  Threat level: {belief.threat_level:.1f}/1.0")

            if belief.patterns:
                lines.append(f"  Patterns you've noticed:")
                for pattern in belief.patterns[-3:]:  # last 3 patterns
                    lines.append(f"    - {pattern}")

            if belief.observations:
                lines.append(f"  Recent behavior:")
                for obs in belief.observations[-2:]:  # last 2 observations
                    lines.append(f"    - {obs}")

        return "\n".join(lines)