"""
Episodic Memory

Chronological log of everything that happened to this agent.
Each round becomes a memory entry with actions, outcomes, and emotional tags.
Used to give agents context about what happened in previous rounds.
"""

from dataclasses import dataclass, field
from config.schemas import ActionType, EmotionalState


@dataclass
class MemoryEntry:
    """A single memory from one round."""
    round_number: int
    what_happened: str          # natural language summary
    who_did_what: dict          # {agent_id: action_type}
    my_action: str              # what I did
    outcome: str                # result of the round
    emotional_tag: EmotionalState  # how I felt
    importance: float = 0.5     # 0=forgettable, 1=critical moment


class EpisodicMemory:
    """
    Stores and retrieves chronological memories for an agent.
    Keeps last N rounds in full detail, older rounds get compressed.
    """

    def __init__(self, agent_id: str, max_detailed: int = 10):
        self.agent_id = agent_id
        self.max_detailed = max_detailed
        self.entries: list[MemoryEntry] = []

    def add(self, entry: MemoryEntry):
        """Add a new memory entry."""
        self.entries.append(entry)

    def get_recent(self, n: int = 5) -> list[MemoryEntry]:
        """Get the N most recent memories."""
        return self.entries[-n:]

    def get_important(self, threshold: float = 0.7) -> list[MemoryEntry]:
        """Get all memories above importance threshold."""
        return [e for e in self.entries if e.importance >= threshold]

    def format_for_prompt(self, max_entries: int = 5) -> str:
        """
        Format memories as context for the agent's LLM call.
        Includes recent rounds + any high-importance moments.
        """
        if not self.entries:
            return "No previous rounds. This is the start of the negotiation."

        # Combine recent + important, deduplicated
        recent = set(id(e) for e in self.get_recent(max_entries))
        important = set(id(e) for e in self.get_important())
        all_ids = recent | important

        selected = [e for e in self.entries if id(e) in all_ids]
        selected.sort(key=lambda e: e.round_number)

        # Cap total entries
        if len(selected) > max_entries + 3:
            selected = selected[-(max_entries + 3):]

        lines = []
        for entry in selected:
            marker = " [KEY MOMENT]" if entry.importance >= 0.7 else ""
            lines.append(
                f"Round {entry.round_number}{marker}: {entry.what_happened} "
                f"(I felt {entry.emotional_tag.value})"
            )

        return "WHAT YOU REMEMBER:\n" + "\n".join(lines)

    def get_round_count(self) -> int:
        """How many rounds this agent has been through."""
        return len(self.entries)