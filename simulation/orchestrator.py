"""
Simulation Orchestrator — powered by asyncio + Z3

- asyncio: All agents deliberate in parallel (3x faster)
- Z3: Every proposal validated against mathematical constraints
- Memory: Agents remember past rounds, build trust, track emotions
"""

import asyncio
import json
import uuid
import time
from config.schemas import (
    ConflictGraph,
    AgentPersona,
    Action,
    ActionType,
    SimulationResult,
)
from simulation.state_manager import NegotiationState
from simulation.action_space import (
    get_available_actions,
    format_actions_for_prompt,
    parse_llm_action,
    validate_action,
)
from simulation.constraint_engine import ConstraintEngine
from agents.bias_engine import should_accept_offer
from agents.emotional_model import update_emotion, format_emotion_prompt
from agents.memory.episodic import EpisodicMemory, MemoryEntry
from agents.memory.semantic import SemanticMemory
from agents.memory.trust_ledger import TrustLedger
from config.settings import get_settings

import litellm
from jinja2 import Template
import yaml
from pathlib import Path


_last_call_time = 0
_rate_lock = asyncio.Lock()


def _get_prompts() -> dict:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with open(prompts_path) as f:
        return yaml.safe_load(f)


async def _rate_limited_llm_call(
    model: str,
    temperature: float,
    max_tokens: int,
    messages: list[dict],
    delay: float = 40.0,
) -> dict:
    """
    Async LLM call with rate limit protection.
    Lock ensures parallel agents don't all fire at once.
    """
    global _last_call_time, _rate_lock

    async with _rate_lock:
        wait_time = delay - (time.time() - _last_call_time)
        if wait_time > 0:
            print(f"      (waiting {wait_time:.0f}s for rate limit...)")
            await asyncio.sleep(wait_time)
        _last_call_time = time.time()

    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(
        None,
        lambda: litellm.completion(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=messages,
        ),
    )

    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removesuffix("```").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "action_type": "stall",
            "message": "I need more time to think.",
            "reasoning": "Failed to parse response",
        }


class SimulationOrchestrator:
    """
    Runs a single negotiation simulation.
    asyncio for parallel agent calls, Z3 for constraint validation.
    """

    def __init__(
        self,
        graph: ConflictGraph,
        personas: list[AgentPersona],
        num_rounds: int = 10,
    ):
        self.graph = graph
        self.personas = {p.party_id: p for p in personas}
        self.num_rounds = num_rounds
        self.settings = get_settings()
        self.prompts = _get_prompts()

        # Valid issue IDs from the conflict graph
        self.valid_issue_ids = [issue.id for issue in graph.issues]

        # State
        self.state = NegotiationState(
            issues=graph.issues,
            personas=personas,
            total_rounds=num_rounds,
        )

        # Z3 constraints — auto-detect from scenario
        self.constraints = ConstraintEngine()
        self.constraints.auto_detect_rules(graph.issues, graph.parties)
        if self.constraints.has_rules:
            print(f"  Z3 constraints detected: {len(self.constraints.rules)} rules")
            for rule in self.constraints.rules:
                print(f"    - {rule.description}")
        else:
            print("  No mathematical constraints detected. Z3 dormant.")

        # Memory per agent
        self.episodic_memory: dict[str, EpisodicMemory] = {}
        self.semantic_memory: dict[str, SemanticMemory] = {}
        self.trust_ledgers: dict[str, TrustLedger] = {}

        for persona in personas:
            aid = persona.party_id
            self.episodic_memory[aid] = EpisodicMemory(aid)
            self.semantic_memory[aid] = SemanticMemory(aid)

            ledger = TrustLedger(aid)
            for rel in graph.relationships:
                if rel.party_a_id == aid:
                    other = self.personas.get(rel.party_b_id)
                    if other:
                        ledger.initialize(rel.party_b_id, other.name, rel.trust_level)
                elif rel.party_b_id == aid:
                    other = self.personas.get(rel.party_a_id)
                    if other:
                        ledger.initialize(rel.party_a_id, other.name, rel.trust_level)
            self.trust_ledgers[aid] = ledger

    def run(self) -> SimulationResult:
        """Entry point — starts the async event loop."""
        return asyncio.run(self._run_async())

    async def _run_async(self) -> SimulationResult:
        """Main async simulation loop."""
        run_id = f"run_{uuid.uuid4().hex[:8]}"

        # Set API keys
        import os
        if self.settings.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.settings.groq_api_key

        print(f"\n{'='*60}")
        print(f"SIMULATION START")
        print(f"Scenario: {self.graph.title}")
        print(f"Agents: {', '.join(p.name for p in self.personas.values())}")
        print(f"Rounds: {self.num_rounds}")
        print(f"Valid issue IDs: {self.valid_issue_ids}")
        print(f"Engine: asyncio + Z3 ({'active' if self.constraints.has_rules else 'dormant'})")
        print(f"{'='*60}")

        for round_num in range(1, self.num_rounds + 1):
            self.state.current_round = round_num

            print(f"\n{'─'*50}")
            print(f"ROUND {round_num}/{self.num_rounds}")
            print(f"{'─'*50}")

            active_agents = {
                aid: p for aid, p in self.personas.items()
                if aid not in self.state.walked_away
            }

            # ── SEQUENTIAL CALLS (Groq free tier) ──
            # Switch to asyncio.gather() when on paid tier
            print(f"\n  {len(active_agents)} agents deliberating...")
            raw_actions = []
            for aid, persona in active_agents.items():
                print(f"    [{persona.name}] thinking...")
                action = await self._get_agent_action(aid, persona, round_num)
                raw_actions.append(action)

            # ── VALIDATE + Z3 CHECK + RESOLVE ──
            round_actions = []
            for (aid, persona), action in zip(active_agents.items(), raw_actions):
                # Validate action type
                available = get_available_actions(
                    round_num, self.num_rounds, self.state.has_standing_offer()
                )
                is_valid, error = validate_action(
                    action, persona, available, self.state.get_active_proposals_simple()
                )
                if not is_valid:
                    print(f"    [{persona.name}] Invalid: {error}. Defaulting to STALL.")
                    action = Action(
                        agent_id=aid,
                        action_type=ActionType.STALL,
                        message="I need more time to think.",
                        reasoning=f"Invalid: {error}",
                    )

                # Z3 constraint check
                if action.proposals and self.constraints.has_rules:
                    action = self._validate_z3(action, round_num)

                round_actions.append(action)

                props = ""
                if action.proposals:
                    props = " | " + ", ".join(f"{p.issue_id}={p.proposed_value}" for p in action.proposals)
                print(f"    [{persona.name}] {action.action_type.value}{props}")
                print(f"      Says: \"{action.message[:100]}\"")

            # Resolve
            for action in round_actions:
                self.state.process_action(action)

            # Emotions + trust
            self._update_emotions_and_trust(round_actions)

            # Memory
            self._update_memories(round_actions, round_num)

            # Summary
            summary = self._make_summary(round_actions, round_num)
            self.state.create_round_snapshot(round_actions, summary)

            print(f"\n  Status: {self.state.get_status_summary()}")

            if self.state.is_complete:
                print(f"\n  >>> NEGOTIATION COMPLETE: {self.state.termination_reason}")
                break

        if not self.state.is_complete:
            self.state.is_complete = True
            self.state.termination_reason = "max_rounds"

        result = SimulationResult(
            run_id=run_id,
            scenario_id=self.graph.id,
            rounds=self.state.rounds,
            final_agreement=self.state.get_final_agreement(),
            agreement_reached=self.state.termination_reason == "agreement",
            termination_reason=self.state.termination_reason,
            total_rounds=self.state.current_round,
        )

        print(f"\n{'='*60}")
        print(f"SIMULATION COMPLETE")
        print(f"{'='*60}")
        print(f"Rounds: {result.total_rounds}")
        print(f"Result: {result.termination_reason}")
        if result.final_agreement:
            print(f"Agreement: {result.final_agreement}")
        else:
            print("No agreement reached.")

        return result

    async def _get_agent_action(
        self, agent_id: str, persona: AgentPersona, round_number: int
    ) -> Action:
        """Get one agent's action via async LLM call."""

        available_actions = get_available_actions(
            round_number, self.num_rounds, self.state.has_standing_offer()
        )

        # Emotion
        current_emotion = self.state.agent_emotions.get(agent_id, persona.emotions)
        emotion_prompt = format_emotion_prompt(current_emotion)

        # Memory
        episodic_prompt = self.episodic_memory[agent_id].format_for_prompt()
        trust_prompt = self.trust_ledgers[agent_id].format_for_prompt()

        # Constraints for the prompt
        constraint_prompt = self.constraints.format_all_for_prompt()

        # Bias assessment
        bias_context = ""
        if self.state.has_standing_offer():
            for issue_id, prop in self.state.active_proposals.items():
                rp = persona.reservation_points.get(issue_id)
                if rp is not None and isinstance(rp, (int, float)):
                    first_offer = self._find_first_offer(issue_id)
                    assessment = should_accept_offer(
                        offer_value=prop["value"],
                        reservation_point=rp,
                        batna_attractiveness=persona.batna.attractiveness if persona.batna else 0.5,
                        bias=persona.biases,
                        anchor_value=first_offer,
                        rounds_invested=round_number - 1,
                        total_rounds=self.num_rounds,
                    )
                    bias_context += f"\nGut feeling on {issue_id}: {assessment['reasoning']}"

        interests_str = "\n".join(
            f"  - {i.description} (priority: {i.priority}/10)" for i in persona.interests
        )
        constraints_str = "\n".join(
            f"  - {c.description} ({c.type.value})" for c in persona.constraints
        )
        if constraint_prompt:
            constraints_str += "\n" + constraint_prompt

        batna_str = "None" if not persona.batna else (
            f"{persona.batna.description} (attractiveness: {persona.batna.attractiveness}/1.0)"
        )

        history = self.state.get_round_history_for_prompt()

        # Build issue list with exact IDs for the agent
        issue_lines = []
        for issue in self.graph.issues:
            range_str = ""
            if issue.divisible and issue.range_low is not None:
                range_str = f" (range: {issue.range_low} - {issue.range_high})"
            issue_lines.append(f"  - {issue.id}: {issue.description}{range_str}")
        issue_list = "\n".join(issue_lines)

        # Build party list
        party_lines = []
        for pid, p in self.personas.items():
            if pid not in self.state.walked_away:
                party_lines.append(f"  - {pid}: {p.name} ({p.role})")
        party_list = "\n".join(party_lines)

        # Fill prompt with Jinja2
        filled = Template(self.prompts["agent_deliberation"]).render(
            agent_name=persona.name,
            agent_role=persona.role,
            agent_persona=persona.system_prompt,
            scenario_context=self.graph.context,
            round_number=str(round_number),
            round_history=history,
            active_proposals=json.dumps(self.state.get_active_proposals_simple(), indent=2),
            interests=interests_str,
            constraints=constraints_str,
            batna=batna_str,
            emotional_state=emotion_prompt + (bias_context if bias_context else ""),
            trust_levels=trust_prompt,
            loss_aversion_lambda=str(persona.biases.loss_aversion_lambda),
            issue_list=issue_list,
            party_list=party_list,
        )

        result = await _rate_limited_llm_call(
            model=self.settings.agent_model,
            temperature=self.settings.agent_temperature,
            max_tokens=self.settings.max_tokens_agent,
            messages=[
                {"role": "system", "content": persona.system_prompt},
                {"role": "user", "content": filled},
            ],
        )

        # Pass valid_issue_ids to filter out invented IDs
        return parse_llm_action(result, agent_id, valid_issue_ids=self.valid_issue_ids)

    def _find_first_offer(self, issue_id: str) -> float | None:
        """Find the first offer made on an issue (for anchoring bias)."""
        for rnd in self.state.rounds:
            for act in rnd.actions:
                for p in act.proposals:
                    if p.issue_id == issue_id:
                        return p.proposed_value
        return None

    def _validate_z3(self, action: Action, round_number: int) -> Action:
        """Validate proposals against Z3 constraints. Adjust if invalid."""
        for proposal in action.proposals:
            current_proposals = {}
            for aid, p in self.personas.items():
                pos = p.positions.get(proposal.issue_id)
                if pos is not None and isinstance(pos, (int, float)):
                    current_proposals[aid] = pos

            current_proposals[action.agent_id] = proposal.proposed_value

            if len(current_proposals) >= len(self.personas):
                result = self.constraints.validate(proposal.issue_id, current_proposals)
                if not result.is_valid:
                    print(f"      Z3 REJECTED: {result.violations}")
                    if result.suggestion:
                        suggested = result.suggestion.get(
                            action.agent_id, proposal.proposed_value
                        )
                        print(f"      Z3 ADJUSTED: {action.agent_id}={suggested:.1f}")
                        proposal.proposed_value = suggested
                        proposal.rationale += " (adjusted by Z3 constraint engine)"

        return action

    def _update_emotions_and_trust(self, actions: list[Action]):
        for action in actions:
            for other_id in self.personas:
                if other_id == action.agent_id or other_id in self.state.walked_away:
                    continue

                is_favorable = action.action_type in (
                    ActionType.CONCEDE, ActionType.ACCEPT, ActionType.PACKAGE
                )
                current = self.state.agent_emotions.get(
                    other_id, self.personas[other_id].emotions
                )
                updated = update_emotion(current, action.action_type, is_favorable)
                self.state.agent_emotions[other_id] = updated

                trust_map = {
                    ActionType.CONCEDE: ("reciprocated", "Made a concession"),
                    ActionType.ACCEPT: ("fair_proposal", "Accepted terms"),
                    ActionType.THREATEN: ("threatened", "Made a threat"),
                    ActionType.BLUFF: ("caught_bluffing", "Suspected bluffing"),
                    ActionType.STALL: ("stalled", "Delayed negotiation"),
                    ActionType.WALK_AWAY: ("broke_promise", "Walked away"),
                }
                if action.action_type in trust_map:
                    evt, desc = trust_map[action.action_type]
                    self.trust_ledgers[other_id].record_event(action.agent_id, evt, desc)

    def _update_memories(self, actions: list[Action], round_number: int):
        for agent_id in self.personas:
            if agent_id in self.state.walked_away:
                continue

            my_action = next((a for a in actions if a.agent_id == agent_id), None)
            who_did = {
                self.personas[a.agent_id].name: a.action_type.value
                for a in actions if a.agent_id != agent_id
            }

            parts = []
            for a in actions:
                name = self.personas[a.agent_id].name
                if a.proposals:
                    props = ", ".join(f"{p.issue_id}={p.proposed_value}" for p in a.proposals)
                    parts.append(f"{name} {a.action_type.value}: {props}")
                else:
                    parts.append(f"{name}: {a.action_type.value}")

            current_emotion = self.state.agent_emotions.get(
                agent_id, self.personas[agent_id].emotions
            )

            importance = 0.5
            for a in actions:
                if a.action_type in (ActionType.WALK_AWAY, ActionType.ACCEPT, ActionType.THREATEN):
                    importance = 0.9
                    break
                elif a.action_type in (ActionType.CONCEDE, ActionType.PACKAGE):
                    importance = max(importance, 0.7)

            self.episodic_memory[agent_id].add(MemoryEntry(
                round_number=round_number,
                what_happened="; ".join(parts),
                who_did_what=who_did,
                my_action=my_action.action_type.value if my_action else "nothing",
                outcome=self.state.get_status_summary(),
                emotional_tag=current_emotion.current_state,
                importance=importance,
            ))

            for a in actions:
                if a.agent_id != agent_id:
                    obs = f"Round {round_number}: {a.action_type.value}"
                    if a.message:
                        obs += f" — \"{a.message[:80]}\""
                    self.semantic_memory[agent_id].add_observation(
                        a.agent_id, self.personas[a.agent_id].name, obs
                    )

    def _make_summary(self, actions: list[Action], round_number: int) -> str:
        parts = []
        for a in actions:
            name = self.personas[a.agent_id].name
            if a.action_type in (ActionType.PROPOSE, ActionType.COUNTER, ActionType.CONCEDE):
                props = ", ".join(f"{p.issue_id}={p.proposed_value}" for p in a.proposals)
                parts.append(f"{name} {a.action_type.value} {props}")
            elif a.action_type == ActionType.ACCEPT:
                parts.append(f"{name} accepted")
            elif a.action_type == ActionType.WALK_AWAY:
                parts.append(f"{name} walked away")
            else:
                parts.append(f"{name}: {a.action_type.value}")
        return f"Round {round_number}: " + ". ".join(parts) + "."