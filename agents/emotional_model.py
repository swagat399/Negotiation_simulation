"""
Emotion Model

Tracks and updates agent emotional states across negotiation rounds.
Emotions affect decision-making: a frustrated agent concedes less,
an anxious agent concedes more, an angry agent may threaten or walk away.
"""

from config.schemas import EmotionProfile, EmotionalState, ActionType


# How each action type affects the receiving agent's emotions
ACTION_EMOTIONAL_IMPACT = {
    ActionType.PROPOSE: {"intensity_delta": 0.0, "likely_state": None},
    ActionType.COUNTER: {"intensity_delta": 0.05, "likely_state": None},
    ActionType.CONCEDE: {"intensity_delta": -0.1, "likely_state": EmotionalState.HOPEFUL},
    ActionType.ACCEPT: {"intensity_delta": -0.2, "likely_state": EmotionalState.HOPEFUL},
    ActionType.THREATEN: {"intensity_delta": 0.25, "likely_state": EmotionalState.ANGRY},
    ActionType.BLUFF: {"intensity_delta": 0.1, "likely_state": None},
    ActionType.STALL: {"intensity_delta": 0.15, "likely_state": EmotionalState.FRUSTRATED},
    ActionType.WALK_AWAY: {"intensity_delta": 0.3, "likely_state": EmotionalState.ANXIOUS},
    ActionType.ALLY: {"intensity_delta": -0.05, "likely_state": None},
    ActionType.PACKAGE: {"intensity_delta": -0.05, "likely_state": EmotionalState.HOPEFUL},
}


def update_emotion(
    current: EmotionProfile,
    received_action: ActionType,
    is_favorable: bool,
    trigger_match: str | None = None,
) -> EmotionProfile:
    """
    Update an agent's emotional state based on what happened this round.

    Args:
        current: Current emotional profile
        received_action: What action was directed at this agent
        is_favorable: Was the action good or bad for this agent?
        trigger_match: If a specific trigger situation was matched, its key

    Returns:
        Updated EmotionProfile
    """
    new_intensity = current.intensity
    new_state = current.current_state

    # Step 1: Apply natural decay (emotions cool down over time)
    new_intensity *= (1 - current.decay_rate)

    # Step 2: Apply action impact
    impact = ACTION_EMOTIONAL_IMPACT.get(
        received_action,
        {"intensity_delta": 0.0, "likely_state": None},
    )

    new_intensity += impact["intensity_delta"]

    # Favorable actions reduce negative emotions
    if is_favorable:
        new_intensity = max(new_intensity - 0.1, 0.0)
        if impact["likely_state"] in (EmotionalState.HOPEFUL,):
            new_state = EmotionalState.HOPEFUL

    # Unfavorable actions amplify negative emotions
    if not is_favorable and impact["likely_state"]:
        new_state = impact["likely_state"]

    # Step 3: Check triggers
    if trigger_match and trigger_match in current.triggers:
        new_state = current.triggers[trigger_match]
        new_intensity = min(new_intensity + 0.2, 1.0)

    # Step 4: Escalation check
    if new_intensity >= current.escalation_threshold:
        # High intensity pushes toward aggressive states
        if new_state in (EmotionalState.FRUSTRATED, EmotionalState.DEFENSIVE):
            new_state = EmotionalState.ANGRY

    # Step 5: Calm down if intensity drops low enough
    if new_intensity < 0.2:
        new_state = EmotionalState.CALM

    # Clamp intensity
    new_intensity = round(max(0.0, min(1.0, new_intensity)), 2)

    return EmotionProfile(
        current_state=new_state,
        intensity=new_intensity,
        triggers=current.triggers,
        decay_rate=current.decay_rate,
        escalation_threshold=current.escalation_threshold,
    )


def get_emotion_modifier(emotion: EmotionProfile) -> dict:
    """
    Translate current emotional state into behavioral modifiers
    that affect the agent's next action.

    Returns:
        Dict with modifiers the simulation engine uses:
        - concession_willingness: float (-0.3 to +0.3)
        - risk_tolerance: float (-0.3 to +0.3)
        - cooperation: float (-0.3 to +0.3)
        - prompt_instruction: str (injected into agent's deliberation)
    """
    state = emotion.current_state
    intensity = emotion.intensity

    modifiers = {
        EmotionalState.CALM: {
            "concession_willingness": 0.0,
            "risk_tolerance": 0.0,
            "cooperation": 0.0,
            "prompt_instruction": "You are calm and thinking clearly. Make rational decisions.",
        },
        EmotionalState.FRUSTRATED: {
            "concession_willingness": -0.15 * intensity,
            "risk_tolerance": 0.1 * intensity,
            "cooperation": -0.1 * intensity,
            "prompt_instruction": (
                f"You are frustrated (intensity: {intensity:.1f}). "
                "You feel the negotiation isn't progressing. You're less willing to concede "
                "and more likely to push harder or make aggressive counter-offers."
            ),
        },
        EmotionalState.ANGRY: {
            "concession_willingness": -0.3 * intensity,
            "risk_tolerance": 0.25 * intensity,
            "cooperation": -0.25 * intensity,
            "prompt_instruction": (
                f"You are angry (intensity: {intensity:.1f}). "
                "You feel disrespected or treated unfairly. You may threaten to walk away, "
                "make ultimatums, or refuse to engage. Concessions feel like surrender."
            ),
        },
        EmotionalState.ANXIOUS: {
            "concession_willingness": 0.15 * intensity,
            "risk_tolerance": -0.2 * intensity,
            "cooperation": 0.1 * intensity,
            "prompt_instruction": (
                f"You are anxious (intensity: {intensity:.1f}). "
                "You worry about losing the deal entirely. You may concede more than you "
                "should just to reach an agreement. Uncertainty feels threatening."
            ),
        },
        EmotionalState.HOPEFUL: {
            "concession_willingness": 0.1 * intensity,
            "risk_tolerance": 0.05 * intensity,
            "cooperation": 0.15 * intensity,
            "prompt_instruction": (
                f"You are hopeful (intensity: {intensity:.1f}). "
                "You sense progress and feel a deal is within reach. You're more willing "
                "to make reasonable concessions to close the gap."
            ),
        },
        EmotionalState.DEFENSIVE: {
            "concession_willingness": -0.2 * intensity,
            "risk_tolerance": -0.15 * intensity,
            "cooperation": -0.15 * intensity,
            "prompt_instruction": (
                f"You are defensive (intensity: {intensity:.1f}). "
                "You feel your position is under attack. You dig in on your current terms "
                "and resist any changes. You may demand justification for every point."
            ),
        },
        EmotionalState.TRIUMPHANT: {
            "concession_willingness": 0.05 * intensity,
            "risk_tolerance": 0.15 * intensity,
            "cooperation": 0.05 * intensity,
            "prompt_instruction": (
                f"You feel triumphant (intensity: {intensity:.1f}). "
                "You believe you're winning. You may push for even more, or you may "
                "be generous enough to close the deal on favorable terms."
            ),
        },
    }

    modifier = modifiers.get(state, modifiers[EmotionalState.CALM])

    # Round numeric values
    return {
        "concession_willingness": round(modifier["concession_willingness"], 3),
        "risk_tolerance": round(modifier["risk_tolerance"], 3),
        "cooperation": round(modifier["cooperation"], 3),
        "prompt_instruction": modifier["prompt_instruction"],
    }


def format_emotion_prompt(emotion: EmotionProfile) -> str:
    """
    Generate emotion section for the agent's deliberation prompt.

    Args:
        emotion: Current emotional profile

    Returns:
        Formatted string describing emotional state and its effects
    """
    modifier = get_emotion_modifier(emotion)
    return (
        f"YOUR EMOTIONAL STATE: {emotion.current_state.value} "
        f"(intensity: {emotion.intensity:.1f}/1.0)\n"
        f"{modifier['prompt_instruction']}"
    )