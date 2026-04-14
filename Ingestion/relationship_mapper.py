"""
Stage 1c: Map relationships between all parties.
Third pass - analyzes power dynamics, trust, and history.
"""

import json
from config.schemas import Party, Relationship, RelationshipType
from Ingestion.llm_client import call_llm


def extract_relationships(
    scenario_text: str, parties: list[Party]
) -> tuple[list[Relationship], str, float]:
    """
    Analyze relationships between all parties.

    Args:
        scenario_text: Raw scenario description
        parties: Previously extracted parties

    Returns:
        Tuple of:
        - List of Relationship objects (one per party pair)
        - Context string (background about the negotiation environment)
        - Time pressure score (0.0 to 1.0)
    """
    parties_json = json.dumps(
        [
            {
                "id": p.id,
                "name": p.name,
                "role": p.role,
                "interests": [
                    {"description": i.description, "priority": i.priority}
                    for i in p.interests
                ],
            }
            for p in parties
        ],
        indent=2,
    )

    result = call_llm(
        prompt_key="relationship_extraction",
        variables={
            "scenario_text": scenario_text,
            "parties_json": parties_json,
        },
    )

    # Build relationships
    relationships = []
    for r in result.get("relationships", []):
        relationships.append(
            Relationship(
                party_a_id=r["party_a_id"],
                party_b_id=r["party_b_id"],
                type=RelationshipType(r["type"]),
                trust_level=r.get("trust_level", 0.5),
                history=r.get("history", ""),
                power_balance=r.get("power_balance", 0.5),
            )
        )

    context = result.get("context", "")
    time_pressure = result.get("time_pressure", 0.5)

    return relationships, context, time_pressure      