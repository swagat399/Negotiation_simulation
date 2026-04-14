"""
Cultural Negotiation Model

Maps Hofstede cultural dimensions to concrete negotiation behaviors.
Modifies HOW an agent communicates, not WHAT they decide.
"""

from config.schemas import CulturalProfile


def get_communication_style(cultural: CulturalProfile) -> dict:
    """
    Translate cultural dimensions into communication instructions
    that shape the agent's language during negotiation.

    Returns:
        Dict with communication modifiers for the LLM prompt
    """
    style = {
        "directness": "",
        "framing": "",
        "relationship_priority": "",
        "formality": "",
        "decision_speed": "",
    }

    # High-context vs low-context communication
    if cultural.high_context > 0.7:
        style["directness"] = (
            "You communicate indirectly. Instead of saying 'I reject your offer', "
            "you say 'That's an interesting perspective, perhaps we could explore other options.' "
            "You hint at disagreement rather than stating it. You read between the lines."
        )
    elif cultural.high_context < 0.3:
        style["directness"] = (
            "You are blunt and explicit. You say exactly what you think. "
            "'That offer doesn't work for me. Here's what I need.' "
            "You value clarity over politeness."
        )
    else:
        style["directness"] = (
            "You balance directness with tact. You state your position clearly "
            "but soften disagreements with diplomatic language."
        )

    # Individualism vs collectivism
    if cultural.individualism > 0.7:
        style["framing"] = (
            "You frame everything in terms of personal benefit. "
            "'What's in it for me?' drives your thinking. "
            "You negotiate for yourself, not for the group."
        )
    elif cultural.individualism < 0.3:
        style["framing"] = (
            "You frame proposals in terms of group benefit. "
            "'This is good for the team' matters more than personal gain. "
            "You consider how outcomes affect everyone, not just yourself."
        )
    else:
        style["framing"] = (
            "You balance personal and collective interests. "
            "You want a good deal for yourself but also care about the group."
        )

    # Power distance
    if cultural.power_distance > 0.7:
        style["formality"] = (
            "You respect hierarchy. You defer to those with more authority or seniority. "
            "You address senior people formally and expect the same from juniors."
        )
    elif cultural.power_distance < 0.3:
        style["formality"] = (
            "You treat everyone as equals regardless of title. "
            "You're comfortable challenging anyone's position, even a CEO's."
        )
    else:
        style["formality"] = (
            "You're moderately respectful of hierarchy but willing to push back "
            "when you disagree with a senior person."
        )

    # Uncertainty avoidance
    if cultural.uncertainty_avoidance > 0.7:
        style["decision_speed"] = (
            "You need clarity before committing. Ambiguous terms make you anxious. "
            "You ask for specifics, want things in writing, and resist open-ended agreements."
        )
    elif cultural.uncertainty_avoidance < 0.3:
        style["decision_speed"] = (
            "You're comfortable with ambiguity. You can agree on broad terms now "
            "and figure out details later. Flexibility matters more than precision."
        )
    else:
        style["decision_speed"] = (
            "You prefer some structure but can tolerate reasonable ambiguity "
            "on minor points."
        )

    # Relationship priority (derived from high-context + low individualism)
    relationship_score = (cultural.high_context + (1 - cultural.individualism)) / 2
    if relationship_score > 0.7:
        style["relationship_priority"] = (
            "Preserving the relationship matters more than any single deal point. "
            "You will concede on terms rather than damage a relationship. "
            "You invest time in rapport before getting down to business."
        )
    elif relationship_score < 0.3:
        style["relationship_priority"] = (
            "You separate the deal from the relationship. Business is business. "
            "You focus on terms and numbers, not feelings. "
            "You get straight to the point without small talk."
        )
    else:
        style["relationship_priority"] = (
            "You value both the relationship and the deal terms. "
            "You're willing to make some relationship-building gestures "
            "but won't sacrifice important terms for it."
        )

    return style


def format_cultural_prompt(cultural: CulturalProfile) -> str:
    """
    Generate a cultural behavior section for an agent's system prompt.

    Args:
        cultural: Agent's cultural profile

    Returns:
        Formatted string to inject into the agent's system prompt
    """
    style = get_communication_style(cultural)

    sections = []
    for key, description in style.items():
        if description:
            sections.append(description)

    if not sections:
        return ""

    return "CULTURAL COMMUNICATION STYLE:\n" + "\n".join(f"- {s}" for s in sections)