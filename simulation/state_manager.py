"""
State Manager

Tracks the entire negotiation state: standing offers, ZOPA estimates,
round history, and agreement status. Provides snapshots for each round.
"""

from config.schemas import (
    Action,
    ActionType,
    RoundState,
    AgentPersona,
    EmotionProfile,
    Issue,
)


class NegotiationState:
    """
    Central state tracker for a single simulation run.
    Every round reads and writes through this object.
    """

    def __init__(
        self,
        issues: list[Issue],
        personas: list[AgentPersona],
        total_rounds: int,
    ):
        self.issues = {issue.id: issue for issue in issues}
        self.personas = {p.party_id: p for p in personas}
        self.total_rounds = total_rounds
        self.current_round = 0

        # Standing offers: {issue_id: {"value": float, "proposed_by": agent_id}}
        self.active_proposals: dict[str, dict] = {}

        # Round history
        self.rounds: list[RoundState] = []

        # Per-agent emotional states (mutable, updated each round)
        self.agent_emotions: dict[str, EmotionProfile] = {
            p.party_id: p.emotions for p in personas
        }

        # Agreement tracker: {issue_id: {"value": float, "accepted_by": [agent_ids]}}
        self.agreements: dict[str, dict] = {}

        # Who has walked away
        self.walked_away: set[str] = set()

        # Negotiation status
        self.is_complete = False
        self.termination_reason = "in_progress"

    def get_active_proposals_simple(self) -> dict[str, float]:
        """Get standing offers as simple {issue_id: value} for prompts."""
        return {
            issue_id: prop["value"]
            for issue_id, prop in self.active_proposals.items()
        }

    def has_standing_offer(self) -> bool:
        """Is there at least one proposal on the table?"""
        return len(self.active_proposals) > 0

    def process_action(self, action: Action):
        """
        Apply an action to the negotiation state.
        Updates standing offers, agreements, and status.
        """
        if action.action_type == ActionType.PROPOSE:
            self._handle_propose(action)

        elif action.action_type == ActionType.COUNTER:
            self._handle_propose(action)  # counter replaces standing offer

        elif action.action_type == ActionType.CONCEDE:
            self._handle_propose(action)  # concession is a new proposal closer to other side

        elif action.action_type == ActionType.ACCEPT:
            self._handle_accept(action)

        elif action.action_type == ActionType.WALK_AWAY:
            self._handle_walk_away(action)

        elif action.action_type == ActionType.PACKAGE:
            self._handle_propose(action)  # package is multi-issue proposal

        elif action.action_type == ActionType.THREATEN:
            pass  # threats don't change state directly, just trust/emotions

        elif action.action_type == ActionType.BLUFF:
            pass  # bluffs are tracked for potential trust damage later

        elif action.action_type == ActionType.STALL:
            pass  # stalling does nothing to state

        elif action.action_type == ActionType.ALLY:
            pass  # coalition tracking is Phase 2

    def _handle_propose(self, action: Action):
        """Handle propose/counter/concede/package actions."""
        for proposal in action.proposals:
            self.active_proposals[proposal.issue_id] = {
                "value": proposal.proposed_value,
                "proposed_by": action.agent_id,
                "rationale": proposal.rationale,
            }

    def _handle_accept(self, action: Action):
        """Handle acceptance of standing offers."""
        # Accept all current standing offers
        for issue_id, prop in self.active_proposals.items():
            if issue_id not in self.agreements:
                self.agreements[issue_id] = {
                    "value": prop["value"],
                    "accepted_by": [prop["proposed_by"], action.agent_id],
                }
            else:
                if action.agent_id not in self.agreements[issue_id]["accepted_by"]:
                    self.agreements[issue_id]["accepted_by"].append(action.agent_id)

        # Check if all parties have agreed on all divisible issues
        self._check_completion()

    def _handle_walk_away(self, action: Action):
        """Handle an agent walking away."""
        self.walked_away.add(action.agent_id)

        # If any party walks away, negotiation may fail
        remaining = len(self.personas) - len(self.walked_away)
        if remaining < 2:
            self.is_complete = True
            self.termination_reason = "walk_away"

    def _check_completion(self):
        """Check if negotiation is complete (all issues agreed on)."""
        divisible_issues = [
            issue_id for issue_id, issue in self.issues.items() if issue.divisible
        ]

        if not divisible_issues:
            return

        all_agreed = all(
            issue_id in self.agreements for issue_id in divisible_issues
        )

        if all_agreed:
            # Check all remaining parties accepted
            active_parties = set(self.personas.keys()) - self.walked_away
            for issue_id in divisible_issues:
                agreed_parties = set(self.agreements[issue_id]["accepted_by"])
                if not active_parties.issubset(agreed_parties):
                    return  # not everyone agreed yet

            self.is_complete = True
            self.termination_reason = "agreement"

    def create_round_snapshot(self, actions: list[Action], summary: str = "") -> RoundState:
        """
        Create a snapshot of the state after this round.
        """
        # Estimate ZOPA for each divisible issue
        zopa_estimate = {}
        for issue_id, issue in self.issues.items():
            if not issue.divisible:
                continue

            # Collect all agents' reservation points for this issue
            reservations = []
            for persona in self.personas.values():
                if persona.party_id in self.walked_away:
                    continue
                rp = persona.reservation_points.get(issue_id)
                if rp is not None:
                    reservations.append(rp)

            if len(reservations) >= 2:
                zopa_estimate[issue_id] = (min(reservations), max(reservations))

        round_state = RoundState(
            round_number=self.current_round,
            actions=actions,
            active_proposals=self.get_active_proposals_simple(),
            agent_emotions={
                agent_id: emotion
                for agent_id, emotion in self.agent_emotions.items()
            },
            trust_updates={},  # filled by orchestrator after trust ledger updates
            zopa_estimate=zopa_estimate,
            round_summary=summary,
        )

        self.rounds.append(round_state)
        return round_state

    def get_round_history_for_prompt(self, max_rounds: int = 5) -> str:
        """
        Format recent round history for an agent's LLM prompt.
        """
        if not self.rounds:
            return "This is the first round. No history yet."

        recent = self.rounds[-max_rounds:]
        lines = []

        for rnd in recent:
            lines.append(f"\n--- Round {rnd.round_number} ---")
            if rnd.round_summary:
                lines.append(rnd.round_summary)
            else:
                for action in rnd.actions:
                    agent_name = self.personas[action.agent_id].name if action.agent_id in self.personas else action.agent_id
                    lines.append(f"  {agent_name}: [{action.action_type.value}] {action.message}")

        return "\n".join(lines)

    def get_final_agreement(self) -> dict[str, float] | None:
        """Get the final agreed values, or None if no agreement."""
        if self.termination_reason != "agreement":
            return None

        return {
            issue_id: details["value"]
            for issue_id, details in self.agreements.items()
        }

    def get_status_summary(self) -> str:
        """Human-readable status of the negotiation."""
        if self.is_complete:
            if self.termination_reason == "agreement":
                terms = self.get_final_agreement()
                return f"AGREEMENT REACHED: {terms}"
            elif self.termination_reason == "walk_away":
                walkers = [self.personas[a].name for a in self.walked_away if a in self.personas]
                return f"NEGOTIATION FAILED: {', '.join(walkers)} walked away"
            elif self.termination_reason == "max_rounds":
                return "NEGOTIATION ENDED: Maximum rounds reached without agreement"
            else:
                return f"NEGOTIATION ENDED: {self.termination_reason}"

        offers = self.get_active_proposals_simple()
        return (
            f"Round {self.current_round}/{self.total_rounds} | "
            f"Standing offers: {offers} | "
            f"Agreements: {len(self.agreements)}/{len(self.issues)} issues | "
            f"Walked away: {len(self.walked_away)}"
        )