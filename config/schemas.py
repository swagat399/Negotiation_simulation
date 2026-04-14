"""
Core data schemas for the Negotiation Simulator Engine.

Every object flowing through the pipeline is defined here.
All modules import from this single source of truth.
"""


from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional
from datetime import datetime


# ============================================
# ENUMS
# ============================================


class InterestType(str, Enum):
    """Why a party wants something."""
    SUBSTANTIVE = "substantive"      # tangible outcomes (money, terms, resources)
    RELATIONAL = "relational"        # relationship preservation, trust, respect
    PROCEDURAL = "procedural"        # how the negotiation is conducted


class ConstraintType(str, Enum):
    HARD = "hard"    # cannot be violated (legal limits, budget caps)
    SOFT = "soft"    # preferred but flexible (reputation concerns)


class RelationshipType(str, Enum):
    ALLY = "ally"
    ADVERSARY = "adversary"
    NEUTRAL = "neutral"
    DEPENDENT = "dependent"          # one party depends on the other
    HIERARCHICAL = "hierarchical"    # boss/employee, parent/subsidiary


class NegotiationStyle(str, Enum):
    """Thomas-Kilmann Conflict Mode Instrument."""
    COMPETING = "competing"          # win at other's expense
    COLLABORATING = "collaborating"  # find win-win
    COMPROMISING = "compromising"    # split the difference
    AVOIDING = "avoiding"            # sidestep the conflict
    ACCOMMODATING = "accommodating"  # yield to preserve relationship


class ActionType(str, Enum):
    """Actions an agent can take each round."""
    PROPOSE = "propose"
    COUNTER = "counter"
    CONCEDE = "concede"
    PACKAGE = "package"       # link multiple issues into one trade
    THREATEN = "threaten"
    BLUFF = "bluff"
    STALL = "stall"
    ALLY = "ally"             # propose coalition with another party
    WALK_AWAY = "walk_away"
    ACCEPT = "accept"


class ChannelType(str, Enum):
    MAIN_TABLE = "main_table"           # visible to all parties
    SIDE_CHANNEL = "side_channel"       # private 1-on-1
    INTERNAL_CAUCUS = "internal_caucus" # within a team


class EmotionalState(str, Enum):
    CALM = "calm"
    FRUSTRATED = "frustrated"
    ANGRY = "angry"
    ANXIOUS = "anxious"
    HOPEFUL = "hopeful"
    DEFENSIVE = "defensive"
    TRIUMPHANT = "triumphant"


# ============================================
# STAGE 1: CONFLICT GRAPH
# ============================================


class Interest(BaseModel):
    """What a party wants and why."""
    id: str = Field(description="Unique identifier, e.g. 'int_salary'")
    description: str = Field(description="What the party wants")
    priority: int = Field(ge=1, le=10, description="1=low priority, 10=critical")
    type: InterestType
    revealed: bool = Field(
        default=True,
        description="Is this interest known to other parties?",
    )
    


class Constraint(BaseModel):
    """Limits on what a party can agree to."""
    id: str
    description: str
    type: ConstraintType
    flexibility_score: float = Field(
        ge=0.0, le=1.0,
        description="0=absolutely rigid, 1=very flexible",
    )
    known_to_others: bool = Field(
        default=False,
        description="Do other parties know about this constraint?",
    )


class BATNA(BaseModel):
    """Best Alternative to Negotiated Agreement - what happens if you walk away."""
    description: str
    attractiveness: float = Field(
        ge=0.0, le=1.0,
        description="0=terrible alternative, 1=great alternative",
    )
    credibility: float = Field(
        ge=0.0, le=1.0,
        description="How believable is this? Bluffs score low.",
    )


class Issue(BaseModel):
    """A specific point being negotiated."""
    id: str
    description: str
    divisible: bool = Field(
        description="Can this be split (salary=yes) or is it binary (who gets the corner office=no)?",
    )
    range_low: Optional[float] = Field(
        default=None,
        description="For divisible issues: minimum possible value",
    )
    range_high: Optional[float] = Field(
        default=None,
        description="For divisible issues: maximum possible value",
    )
    linked_issues: list[str] = Field(
        default_factory=list,
        description="IDs of issues that could be traded against this one",
    )


class Relationship(BaseModel):
    """How two parties relate to each other."""
    party_a_id: str
    party_b_id: str
    type: RelationshipType
    trust_level: float = Field(
        ge=0.0, le=1.0,
        description="0=zero trust, 1=complete trust",
    )
    history: str = Field(
        default="",
        description="Brief description of prior interactions",
    )
    power_balance: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="0=A dominates, 0.5=equal, 1=B dominates",
    )


class Party(BaseModel):
    """A participant in the negotiation."""
    id: str = Field(description="Unique identifier, e.g. 'party_alice'")
    name: str
    role: str = Field(description="Their role in the context, e.g. 'CTO and co-founder'")
    interests: list[Interest] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    batna: Optional[BATNA] = None
    positions: dict[str,Optional[ float| str]] = Field(
        default_factory=dict,
        description="Initial positions per issue. Key=issue_id, Value=desired value.",
    )
    reservation_points: dict[str, Optional[float|str]] = Field(
        default_factory=dict,
        description="Walk-away points per issue. Key=issue_id, Value=minimum acceptable.",
    )


class ConflictGraph(BaseModel):
    """
    Complete structured representation of a negotiation scenario.
    This is the OUTPUT of Stage 1 (Ingestion) and INPUT to Stage 2 (Agent Construction).
    """
    id: str = Field(description="Unique scenario identifier")
    title: str = Field(description="Short label for the negotiation")
    summary: str = Field(description="2-3 sentence overview of the situation")
    parties: list[Party]
    issues: list[Issue]
    relationships: list[Relationship]
    context: str = Field(
        default="",
        description="Background: industry, market conditions, timing pressures",
    )
    time_pressure: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="0=no deadline, 1=extreme urgency",
    )
    tier: int = Field(default=1, ge=1, le=4)


# ============================================
# STAGE 2: AGENT PERSONAS
# ============================================


class PersonalityProfile(BaseModel):
    """Big Five (OCEAN) personality traits. Each 0.0 to 1.0."""
    openness: float = Field(ge=0.0, le=1.0, description="Curiosity, creativity")
    conscientiousness: float = Field(ge=0.0, le=1.0, description="Discipline, organization")
    extraversion: float = Field(ge=0.0, le=1.0, description="Sociability, assertiveness")
    agreeableness: float = Field(ge=0.0, le=1.0, description="Cooperation, empathy")
    neuroticism: float = Field(ge=0.0, le=1.0, description="Emotional volatility, anxiety")


class CulturalProfile(BaseModel):
    """Based on Hofstede Cultural Dimensions."""
    high_context: float = Field(
        ge=0.0, le=1.0,
        description="0=direct/explicit communication, 1=indirect/contextual",
    )
    individualism: float = Field(
        ge=0.0, le=1.0,
        description="0=collectivist (group harmony), 1=individualist (personal gain)",
    )
    power_distance: float = Field(
        ge=0.0, le=1.0,
        description="0=egalitarian, 1=hierarchical (respects authority)",
    )
    uncertainty_avoidance: float = Field(
        ge=0.0, le=1.0,
        description="0=comfortable with ambiguity, 1=needs clear rules",  
    )


class BiasProfile(BaseModel):
    """Cognitive biases that affect decision-making."""
    anchoring_strength: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="How strongly first offers anchor this agent's thinking",
    )
    loss_aversion_lambda: float = Field(
        default=2.25, ge=1.0, le=4.0,
        description="Kahneman's lambda: losses feel this many times worse than equivalent gains",
    )
    sunk_cost_sensitivity: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="How much past investment influences current decisions",
    )
    confirmation_bias: float = Field(
        default=0.4, ge=0.0, le=1.0,
        description="Tendency to seek info confirming existing beliefs",
    )


class EmotionProfile(BaseModel):
    """Emotional state and triggers."""
    current_state: EmotionalState = Field(default=EmotionalState.CALM)
    intensity: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="How strongly the current emotion is felt",
    )
    triggers: dict[str, EmotionalState] = Field(
        default_factory=dict,
        description="Situation descriptions mapped to emotional reactions",
    )
    decay_rate: float = Field(
        default=0.2, ge=0.0, le=1.0,
        description="How fast emotions cool down between rounds. 0=holds grudges, 1=forgets instantly.",
    )
    escalation_threshold: float = Field(
        default=0.7, ge=0.0, le=1.0,
        description="Intensity level that triggers aggressive behavior",
    )


class AgentPersona(BaseModel):
    """
    Complete agent profile built from a Party node in the Conflict Graph.
    This is the OUTPUT of Stage 2 and INPUT to Stage 3 (Simulation).
    """
    party_id: str = Field(description="Links back to the Party in the ConflictGraph")
    name: str
    role: str
    background: str = Field(description="Brief backstory that informs behavior")

    # The five behavioral layers
    personality: PersonalityProfile
    negotiation_style: NegotiationStyle
    cultural: CulturalProfile
    biases: BiasProfile
    emotions: EmotionProfile

    # From the original Party
    interests: list[Interest]
    constraints: list[Constraint] = Field(default_factory=list)
    batna: Optional[BATNA] = None
    positions: dict[str, Optional[float |  str]] = Field(default_factory=dict)
    reservation_points: dict[str, Optional[float|str]] = Field(default_factory=dict)

    # System prompt fragment (generated during construction)
    system_prompt: str = Field(
        default="",
        description="Pre-built system prompt encoding this persona for LLM calls",
    )


# ============================================
# STAGE 3: SIMULATION
# ============================================


class Proposal(BaseModel):
    """A concrete offer on one or more issues."""
    issue_id: str
    proposed_value: float
    rationale: str = Field(description="Agent's stated reason for this offer")


class Action(BaseModel):
    """A single action taken by an agent in a round."""
    agent_id: str
    action_type: ActionType
    channel: ChannelType = Field(default=ChannelType.MAIN_TABLE)
    target_agent_id: Optional[str] = Field(
        default=None,
        description="For directed actions (counter, threaten, ally)",
    )
    proposals: list[Proposal] = Field(
        default_factory=list,
        description="For propose/counter/package actions",
    )
    message: str = Field(
        default="",
        description="What the agent says (natural language)",
    )
    reasoning: str = Field(
        default="",
        description="Internal reasoning (not visible to other agents)",
    )


class RoundState(BaseModel):
    """Snapshot of the negotiation state after a round."""
    round_number: int
    actions: list[Action] = Field(default_factory=list)
    active_proposals: dict[str, float] = Field(
        default_factory=dict,
        description="Currently standing offers per issue. Key=issue_id.",
    )
    agent_emotions: dict[str, EmotionProfile] = Field(
        default_factory=dict,
        description="Emotional state of each agent after this round",
    )
    trust_updates: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Trust changes. Key=agent_id, Value={other_agent_id: trust_delta}",
    )
    zopa_estimate: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="Estimated Zone of Possible Agreement per issue",
    )
    round_summary: str = Field(
        default="",
        description="LLM-generated summary of what happened this round",
    )


class SimulationConfig(BaseModel):
    """Configuration for a simulation run."""
    scenario_id: str
    tier: int = Field(default=2, ge=1, le=4)
    num_rounds: int = Field(default=15, ge=1, le=100)
    num_runs: int = Field(default=100, ge=1, le=1000)
    enable_side_channels: bool = Field(default=False)
    enable_environmental_pressure: bool = Field(default=False)
    random_seed: Optional[int] = Field(
        default=None,
        description="For reproducible simulations",
    )

class SimulationResult(BaseModel):
    """Output of a single simulation run."""
    run_id: str
    scenario_id: str
    rounds: list[RoundState]
    final_agreement: Optional[dict[str, float]] = Field(
        default=None,
        description="Final agreed values per issue. None if negotiation failed.",
    )
    agreement_reached: bool = Field(default=False)
    termination_reason: str = Field(
        default="max_rounds",
        description="Why the simulation ended: agreement, walk_away, max_rounds, deadlock",
    )
    total_rounds: int = Field(default=0)
    metadata: dict = Field(
        default_factory=dict,
        description="Timing, token usage, cost tracking",
    )


# ============================================
# STAGE 4: ANALYSIS & REPORTING
# ============================================


class SettlementZone(BaseModel):
    """Predicted settlement range for a single issue."""
    issue_id: str
    most_likely_value: float
    confidence_low: float = Field(description="Lower bound of 80% confidence interval")
    confidence_high: float = Field(description="Upper bound of 80% confidence interval")
    agreement_probability: float = Field(
        ge=0.0, le=1.0,
        description="Probability that this issue reaches agreement at all",
    )


class DealBreaker(BaseModel):
    """An issue or position likely to cause negotiation failure."""
    issue_id: str
    description: str
    risk_level: float = Field(
        ge=0.0, le=1.0,
        description="0=minor friction, 1=will definitely kill the deal",
    )
    triggered_by: str = Field(
        description="What causes this deal-breaker to activate",
    )
    mitigation: str = Field(
        description="Suggested approach to defuse this risk",
    )


class CoalitionPattern(BaseModel):
    """An observed alliance pattern across simulation runs."""
    members: list[str] = Field(description="Agent IDs in this coalition")
    frequency: float = Field(
        ge=0.0, le=1.0,
        description="How often this coalition formed across runs",
    )
    trigger: str = Field(description="What causes this coalition to form")
    effect: str = Field(description="How this coalition changes the negotiation dynamics")


class PredictionReport(BaseModel):
    """
    Final output of the engine. Aggregated analysis across all simulation runs.
    """
    scenario_id: str
    scenario_title: str
    total_runs: int
    agreement_rate: float = Field(
        ge=0.0, le=1.0,
        description="Fraction of runs that reached agreement",
    )
    settlement_zones: list[SettlementZone]
    deal_breakers: list[DealBreaker]
    coalition_patterns: list[CoalitionPattern] = Field(default_factory=list)
    optimal_concession_sequence: list[str] = Field(
        default_factory=list,
        description="Ordered list of concessions that most often lead to agreement",
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Overall prediction confidence based on convergence + sensitivity + completeness",
    )
    strategic_playbook: str = Field(
        default="",
        description="LLM-generated tactical recommendations",
    )
    narrative_summary: str = Field(
        default="",
        description="LLM-generated plain-language summary of findings",
    )
    generated_at: datetime = Field(default_factory=datetime.now)
    metadata: dict = Field(
        default_factory=dict,
        description="Total cost, total tokens, timing breakdown",
    )