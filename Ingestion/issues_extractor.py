"""
Stage 1b: Extract negotiable issues and each party's positions on them.
Second pass - uses previously extracted parties for context.
"""

import json
from config.schemas import Party, Issue
from Ingestion.llm_client import call_llm


def extract_issues(
    scenario_text: str, parties: list[Party]
) -> tuple[list[Issue], dict[str, dict[str, dict[str, float]]]]:
    """
    Extract all negotiable issues and party positions.

    Args:
        scenario_text: Raw scenario description
        parties: Previously extracted parties (from entity_extractor)

    Returns:
        Tuple of:
        - List of Issue objects
        - Position map: {party_id: {issue_id: {"desired": X, "reservation": Y}}}
    """
    # Serialize parties for the prompt
    parties_json = json.dumps(
        [{"id": p.id, "name": p.name, "role": p.role} for p in parties],
        indent=2,
    )

    result = call_llm(
        prompt_key="issue_extraction",
        variables={
            "scenario_text": scenario_text,
            "parties_json": parties_json,
        },
    )

    # Build issues
    issues = []
    for i in result.get("issues", []):
        issues.append(
            Issue(
                id=i["id"],
                description=i["description"],
                divisible=i.get("divisible", True),
                range_low=i.get("range_low"),
                range_high=i.get("range_high"),
                linked_issues=i.get("linked_issues", []),
            )
        )

    # Extract position map
    position_map = result.get("party_positions", {})

    return issues, position_map