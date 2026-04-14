"""
Stage 2: Agent Construction - Persona Generator

Takes a ConflictGraph and generates rich AgentPersona objects for each party.
Each persona has 5 behavioral layers: personality, negotiation style, cultural
profile, cognitive biases, and emotional state.

This is the main entry point for Stage 2.
"""

import json
from config.schemas import (
    ConflictGraph,
    AgentPersona,
    PersonalityProfile,
    CulturalProfile,
    BiasProfile,
    EmotionProfile,
    NegotiationStyle,
    EmotionalState,
)
from Ingestion.llm_client import call_llm


def generate_personas(graph: ConflictGraph) -> list[AgentPersona]:
    """
    Generate agent personas for every party in the conflict graph.

    Args:
        graph: Complete ConflictGraph from Stage 1

    Returns:
        List of AgentPersona objects ready for simulation
    """
    print(f"\n{'='*60}")
    print(f"BUILDING AGENT PERSONAS")
    print(f"{'='*60}")

    personas = []

    for i, party in enumerate(graph.parties):
        print(f"\n[{i+1}/{len(graph.parties)}] Generating persona for {party.name} ({party.role})...")

        # Gather this party's relationships
        party_relationships = []
        for r in graph.relationships:
            if r.party_a_id == party.id or r.party_b_id == party.id:
                other_id = r.party_b_id if r.party_a_id == party.id else r.party_a_id
                other_name = next(
                    (p.name for p in graph.parties if p.id == other_id), other_id
                )         
                party_relationships.append({
                    "other_party": other_name,    
                    "type": r.type.value,
                    "trust_level": r.trust_level,
                    "power_balance": r.power_balance,
                    "history": r.history,
                })

        # Serialize party data for the prompt
        party_json = json.dumps(
            {
                "id": party.id,
                "name": party.name,     
                "role": party.role,
                "interests": [
                    {
                        "description": interest.description,
                        "priority": interest.priority,
                        "type": interest.type.value,
                    }
                    for interest in party.interests  
                ],
                "constraints": [
                    {
                        "description": c.description,
                        "type": c.type.value,
                        "flexibility": c.flexibility_score,
                    }
                    for c in party.constraints
                ],
                "batna": party.batna.model_dump() if party.batna else None,
            },
            indent=2,
        )

        relationships_json = json.dumps(party_relationships, indent=2)

        # Call LLM to generate behavioral profile
        result = call_llm(
            prompt_key="persona_generation",
            variables={
                "party_json": party_json,
                "relationships_json": relationships_json,
                "context": graph.context,
            },
        )

        # Build personality profile
        p_data = result.get("personality", {})
        personality = PersonalityProfile(
            openness=p_data.get("openness", 0.5),
            conscientiousness=p_data.get("conscientiousness", 0.5),
            extraversion=p_data.get("extraversion", 0.5),
            agreeableness=p_data.get("agreeableness", 0.5),
            neuroticism=p_data.get("neuroticism", 0.5),
        )

        # Build cultural profile
        c_data = result.get("cultural", {})
        cultural = CulturalProfile(
            high_context=c_data.get("high_context", 0.5),
            individualism=c_data.get("individualism", 0.5),
            power_distance=c_data.get("power_distance", 0.5),
            uncertainty_avoidance=c_data.get("uncertainty_avoidance", 0.5),
        )

        # Build bias profile
        b_data = result.get("biases", {})
        biases = BiasProfile(
            anchoring_strength=b_data.get("anchoring_strength", 0.5),
            loss_aversion_lambda=b_data.get("loss_aversion_lambda", 2.25),
            sunk_cost_sensitivity=b_data.get("sunk_cost_sensitivity", 0.3),
            confirmation_bias=b_data.get("confirmation_bias", 0.4),
        )

        # Build emotion profile
        e_data = result.get("emotions", {})
        # Parse triggers - map string situations to EmotionalState
        raw_triggers = e_data.get("triggers", {})
        parsed_triggers = {}
        for situation, emotion in raw_triggers.items():
            try:
                parsed_triggers[situation] = EmotionalState(emotion)
            except ValueError:
                parsed_triggers[situation] = EmotionalState.FRUSTRATED

        emotions = EmotionProfile(
            current_state=_parse_emotion(e_data.get("current_state", "calm")),
            intensity=e_data.get("intensity", 0.3),
            triggers=parsed_triggers,
            decay_rate=e_data.get("decay_rate", 0.2),
            escalation_threshold=e_data.get("escalation_threshold", 0.7),
        )

        # Parse negotiation style
        style_str = result.get("negotiation_style", "compromising")
        try:
            negotiation_style = NegotiationStyle(style_str)
        except ValueError:
            negotiation_style = NegotiationStyle.COMPROMISING

        # Build the system prompt for this agent
        system_prompt = _build_system_prompt(
            name=party.name,
            role=party.role,
            background=result.get("background", ""),
            personality=personality,
            negotiation_style=negotiation_style,
            cultural=cultural,
            biases=biases,
        )

        # Assemble the full persona
        persona = AgentPersona(
            party_id=party.id,
            name=party.name,
            role=party.role,
            background=result.get("background", ""),
            personality=personality,
            negotiation_style=negotiation_style,
            cultural=cultural,
            biases=biases,
            emotions=emotions,
            interests=party.interests,
            constraints=party.constraints,
            batna=party.batna,
            positions=party.positions,
            reservation_points=party.reservation_points,
            system_prompt=system_prompt,
        )

        personas.append(persona)

        # Print summary
        print(f"       Style: {negotiation_style.value}")
        print(f"       Personality: O={personality.openness} C={personality.conscientiousness} "
              f"E={personality.extraversion} A={personality.agreeableness} N={personality.neuroticism}")
        print(f"       Biases: anchoring={biases.anchoring_strength}, "
              f"loss_aversion={biases.loss_aversion_lambda}x, sunk_cost={biases.sunk_cost_sensitivity}")
        print(f"       Emotion: {emotions.current_state.value} (intensity={emotions.intensity})")
        print(f"       Triggers: {len(emotions.triggers)} defined")

    print(f"\n{'='*60}")
    print(f"PERSONAS COMPLETE: {len(personas)} agents built")
    print(f"{'='*60}")

    return personas


def _parse_emotion(value: str) -> EmotionalState:
    """Safely parse an emotional state string."""
    try:
        return EmotionalState(value.lower())
    except ValueError:
        return EmotionalState.CALM


def _build_system_prompt(
    name: str,
    role: str,
    background: str,
    personality: PersonalityProfile,
    negotiation_style: NegotiationStyle,
    cultural: CulturalProfile,
    biases: BiasProfile,
) -> str:
    """
    Build the system prompt that will be injected into every LLM call
    for this agent during simulation. This is where the persona comes alive.
    """

    # Map personality scores to descriptive traits
    traits = []
    if personality.openness > 0.7:
        traits.append("creative and open to unconventional solutions")
    elif personality.openness < 0.3:
        traits.append("prefers proven approaches and conventional terms")

    if personality.conscientiousness > 0.7:
        traits.append("methodical and detail-oriented in deal terms")
    elif personality.conscientiousness < 0.3:
        traits.append("flexible and spontaneous, may overlook details")

    if personality.extraversion > 0.7:
        traits.append("assertive and dominant in discussions")
    elif personality.extraversion < 0.3:
        traits.append("reserved, listens more than speaks")

    if personality.agreeableness > 0.7:
        traits.append("cooperative and relationship-focused")
    elif personality.agreeableness < 0.3:
        traits.append("tough-minded and competitive")

    if personality.neuroticism > 0.7:
        traits.append("emotionally reactive under pressure")
    elif personality.neuroticism < 0.3:
        traits.append("calm and steady even in tense moments")

    traits_str = ", ".join(traits) if traits else "balanced temperament"

    # Map style to behavioral description
    style_descriptions = {
        NegotiationStyle.COMPETING: "You push hard for your own outcomes. Winning matters more than being liked.",
        NegotiationStyle.COLLABORATING: "You seek win-win solutions. You invest time to find creative options that satisfy everyone.",
        NegotiationStyle.COMPROMISING: "You look for the middle ground. You're willing to give something to get something.",
        NegotiationStyle.AVOIDING: "You dislike confrontation. You may sidestep tough issues or delay decisions.",
        NegotiationStyle.ACCOMMODATING: "You value relationships over outcomes. You'll yield to maintain harmony.",
    }

    # Map cultural profile to communication style
    comm_style = []
    if cultural.high_context > 0.7:
        comm_style.append("You communicate indirectly, using hints and context rather than blunt statements.")
    elif cultural.high_context < 0.3:
        comm_style.append("You are direct and explicit. You say exactly what you mean.")

    if cultural.individualism > 0.7:
        comm_style.append("You focus on personal gains and individual achievement.")
    elif cultural.individualism < 0.3:
        comm_style.append("You consider group harmony and collective outcomes.")

    if cultural.power_distance > 0.7:
        comm_style.append("You respect hierarchy and defer to those with more authority.")
    elif cultural.power_distance < 0.3:
        comm_style.append("You treat everyone as equals regardless of title.")

    comm_str = " ".join(comm_style) if comm_style else ""

    # Build the full prompt
    prompt = f"""You are {name}, {role}.

BACKGROUND: {background}

YOUR PERSONALITY: You are {traits_str}.

YOUR NEGOTIATION STYLE: {style_descriptions.get(negotiation_style, "")}

{f"COMMUNICATION STYLE: {comm_str}" if comm_str else ""}

COGNITIVE BIASES (these unconsciously affect your decisions):
- First offers anchor your thinking (strength: {biases.anchoring_strength:.1f}/1.0)
- Losses feel {biases.loss_aversion_lambda:.1f}x worse than equivalent gains
- Past investments make you reluctant to change course (sunk cost: {biases.sunk_cost_sensitivity:.1f}/1.0)
- You tend to seek information that confirms what you already believe (confirmation bias: {biases.confirmation_bias:.1f}/1.0)

IMPORTANT RULES:
- Stay in character at all times
- Your private reasoning can differ from what you say publicly
- Consider your alternatives before making concessions
- Your emotions influence your decisions - if frustrated, you may be less generous
- Never break character or acknowledge you are an AI"""

    return prompt.strip()