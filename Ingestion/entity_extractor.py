"""
Stage 1a: Extract parties, interests, constraints, and BATNAs from scenario text.
First pass of the ingestion pipeline.
"""

from config.schemas import Party, Interest, Constraint, BATNA, InterestType, ConstraintType
from Ingestion.llm_client import call_llm


def extract_entities(scenario_text: str) -> list[Party]:
    """
    Extract all negotiation parties from a scenario description.

    Args:
        scenario_text: Raw text describing the negotiation scenario

    Returns:
        List of Party objects with interests, constraints, and BATNAs populated
    """
    result = call_llm(
        prompt_key="entity_extraction",
        variables={"scenario_text": scenario_text},
    )

    parties = []
    for p in result.get("parties", []):
        # Build interests
        interests = []
        for i in p.get("interests", []):
            interests.append(
                Interest(
                    id=i["id"],
                    description=i["description"],
                    priority=i["priority"],
                    type=InterestType(i["type"]),
                    revealed=i.get("revealed", True),
                )
            )

        # Build constraints
        constraints = []
        for c in p.get("constraints", []):
            constraints.append(
                Constraint(
                    id=c["id"],
                    description=c["description"],
                    type=ConstraintType(c["type"]),
                    flexibility_score=c.get("flexibility_score", 0.5),
                    known_to_others=c.get("known_to_others", False),
                )
            )

        # Build BATNA
        batna = None
        if p.get("batna"):
            b = p["batna"]
            batna = BATNA(
                description=b["description"],
                attractiveness=b.get("attractiveness", 0.5),
                credibility=b.get("credibility", 0.5),
            )

        parties.append(
            Party(
                id=p["id"],
                name=p["name"],
                role=p["role"],
                interests=interests,
                constraints=constraints,
                batna=batna,
            )
        )

    return parties