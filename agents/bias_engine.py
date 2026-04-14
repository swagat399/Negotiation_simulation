"""
Cognitive Bias Engine

Applies behavioral economics biases to agent decision-making.
These modify how agents perceive values, offers, and concessions
BEFORE the LLM makes a decision.

This is not prompt engineering — it's mathematical modification
of the inputs the agent sees.
"""

from config.schemas import BiasProfile


def apply_anchoring(
    perceived_value: float,
    anchor_value: float,
    bias: BiasProfile,
) -> float:
    """
    First offers pull perception toward the anchor.

    If someone opens at 60%, your internal sense of "fair" shifts
    toward 60% even if your target was 40%.

    Args:
        perceived_value: What the agent thinks is fair
        anchor_value: The first offer made (by anyone)
        bias: Agent's bias profile

    Returns:
        Adjusted perceived value, pulled toward the anchor
    """
    strength = bias.anchoring_strength
    adjusted = perceived_value + strength * (anchor_value - perceived_value)
    return round(adjusted, 2)


def apply_loss_aversion(
    current_position: float,
    proposed_concession: float,
    bias: BiasProfile,
) -> float:
    """
    Losses feel lambda-times worse than equivalent gains.
    (Kahneman & Tversky, default lambda = 2.25)

    A concession of 5% feels like losing 11.25% to a loss-averse agent.
    This makes agents resist concessions more strongly than they pursue gains.

    Args:
        current_position: Agent's current offer/position
        proposed_concession: How much they'd give up
        bias: Agent's bias profile

    Returns:
        Perceived pain of the concession (always >= actual concession)
    """
    actual_loss = abs(proposed_concession)
    perceived_loss = actual_loss * bias.loss_aversion_lambda
    return round(perceived_loss, 2)


def apply_sunk_cost(
    rounds_invested: int,
    total_rounds: int,
    bias: BiasProfile,
) -> float:
    """
    The more rounds spent negotiating, the harder it is to walk away.

    An agent 8 rounds into a 10-round negotiation will resist walking
    away even if their BATNA is better, because they've "invested too much."

    Args:
        rounds_invested: How many rounds have passed
        total_rounds: Total planned rounds
        bias: Agent's bias profile

    Returns:
        Walk-away resistance score (0.0 = no resistance, 1.0 = won't leave)
    """
    investment_ratio = rounds_invested / max(total_rounds, 1)
    resistance = investment_ratio * bias.sunk_cost_sensitivity
    return round(min(resistance, 1.0), 2)


def should_accept_offer(
    offer_value: float,
    reservation_point: float,
    batna_attractiveness: float,
    bias: BiasProfile,
    anchor_value: float | None = None,
    rounds_invested: int = 0,
    total_rounds: int = 10,
) -> dict:
    """
    Comprehensive bias-adjusted evaluation of whether to accept an offer.

    Combines all biases into a single assessment that the LLM can use
    as guidance (not as a hard rule — the LLM still decides).

    Args:
        offer_value: The value being offered (e.g., equity %)
        reservation_point: Agent's walk-away point
        batna_attractiveness: How good their alternative is (0-1)
        bias: Agent's bias profile
        anchor_value: First offer made (if any)
        rounds_invested: Rounds elapsed
        total_rounds: Total planned rounds

    Returns:
        Dict with bias-adjusted assessment:
        - rational_accept: bool (should they accept purely rationally?)
        - biased_accept: bool (will they accept given biases?)
        - perceived_value: float (how good the offer feels)
        - walk_away_resistance: float (sunk cost making them stay)
        - concession_pain: float (how much it hurts to accept less than wanted)
        - reasoning: str (explanation for the LLM)
    """
    # Step 1: Rational baseline
    rational_accept = offer_value >= reservation_point

    # Step 2: Apply anchoring (if there was a first offer)
    if anchor_value is not None:
        perceived_value = apply_anchoring(offer_value, anchor_value, bias)
    else:
        perceived_value = offer_value

    # Step 3: Calculate concession pain
    concession_from_ideal = abs(offer_value - reservation_point)
    concession_pain = apply_loss_aversion(offer_value, concession_from_ideal, bias)

    # Step 4: Calculate sunk cost resistance to walking away
    walk_away_resistance = apply_sunk_cost(rounds_invested, total_rounds, bias)

    # Step 5: Bias-adjusted decision
    # High walk-away resistance makes them more likely to accept
    # High concession pain makes them less likely to accept
    # BATNA attractiveness makes them more likely to reject
    accept_score = 0.0

    if rational_accept:
        accept_score += 0.4

    # Sunk cost pushes toward accepting
    accept_score += walk_away_resistance * 0.3

    # Good BATNA pushes toward rejecting
    accept_score -= batna_attractiveness * 0.3

    # Concession pain pushes toward rejecting (normalized)
    if concession_pain > 0:
        normalized_pain = min(concession_pain / 100, 0.3)
        accept_score -= normalized_pain

    biased_accept = accept_score > 0.3

    # Build reasoning for the LLM
    reasoning_parts = []
    if anchor_value is not None and abs(perceived_value - offer_value) > 1:
        reasoning_parts.append(
            f"The first offer of {anchor_value} is influencing your perception. "
            f"This offer feels like {perceived_value:.1f} rather than its actual value of {offer_value}."
        )
    if walk_away_resistance > 0.3:
        reasoning_parts.append(
            f"You've invested {rounds_invested} rounds in this negotiation. "
            f"Walking away now would feel like wasting that effort (resistance: {walk_away_resistance:.1f})."
        )
    if concession_pain > concession_from_ideal * 1.5:
        reasoning_parts.append(
            f"Accepting this feels {bias.loss_aversion_lambda:.1f}x worse than the actual concession. "
            f"The real gap is {concession_from_ideal:.1f}, but it feels like {concession_pain:.1f}."
        )
    if batna_attractiveness > 0.7:
        reasoning_parts.append(
            f"Your alternative option is quite attractive ({batna_attractiveness:.1f}/1.0). "
            f"You could walk away and still be fine."
        )

    reasoning = " ".join(reasoning_parts) if reasoning_parts else "No strong biases affecting this decision."

    return {
        "rational_accept": rational_accept,
        "biased_accept": biased_accept,
        "perceived_value": perceived_value,
        "walk_away_resistance": walk_away_resistance,
        "concession_pain": concession_pain,
        "reasoning": reasoning,
    }