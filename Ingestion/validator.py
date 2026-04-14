"""
Validates a ConflictGraph for completeness and consistency.
Catches missing data before it causes downstream failures.
"""

from config.schemas import ConflictGraph


def validate_graph(graph: ConflictGraph) -> list[str]:
    """
    Validate a ConflictGraph for completeness.

    Returns:
        List of warning messages. Empty list = all good.
    """
    warnings = []

    # Must have at least 2 parties
    if len(graph.parties) < 2:
        warnings.append(f"Only {len(graph.parties)} party found. Need at least 2 for a negotiation.")

    # Must have at least 1 issue
    if len(graph.issues) < 1:
        warnings.append("No issues found. What are they negotiating about?")

    # Every party should have at least 1 interest
    for party in graph.parties:
        if len(party.interests) == 0:
            warnings.append(f"Party '{party.name}' has no interests extracted.")

    # Every party should have a BATNA
    for party in graph.parties:
        if party.batna is None:
            warnings.append(f"Party '{party.name}' has no BATNA. This weakens simulation accuracy.")

    # Check relationship coverage - every pair should have one
    party_ids = {p.id for p in graph.parties}
    covered_pairs = set()
    for r in graph.relationships:
        pair = tuple(sorted([r.party_a_id, r.party_b_id]))
        covered_pairs.add(pair)

    expected_pairs = set()
    party_list = list(party_ids)
    for i in range(len(party_list)):
        for j in range(i + 1, len(party_list)):
            expected_pairs.add(tuple(sorted([party_list[i], party_list[j]])))

    missing_pairs = expected_pairs - covered_pairs
    if missing_pairs:
        for pair in missing_pairs:
            warnings.append(f"Missing relationship between {pair[0]} and {pair[1]}.")

    # Check positions exist for divisible issues
    for party in graph.parties:
        for issue in graph.issues:
            if issue.divisible and issue.id not in party.positions:
                warnings.append(
                    f"Party '{party.name}' has no position on divisible issue '{issue.description}'."
                )

    return warnings