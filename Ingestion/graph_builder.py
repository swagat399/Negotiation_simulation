"""
Stage 1 Orchestrator: Runs the full conflict graph extraction pipeline.

Takes raw scenario text → calls each extractor in sequence → assembles
and validates the final ConflictGraph.

This is the main entry point for Stage 1.
"""

import uuid
import json
from config.schemas import ConflictGraph
from Ingestion.entity_extractor import extract_entities
from Ingestion.issues_extractor import extract_issues
from Ingestion.relationship_mapper import extract_relationships
from Ingestion.validator import validate_graph
from Ingestion.llm_client import call_llm


def build_conflict_graph(scenario_text: str, tier: int = 2) -> ConflictGraph:
    """
    Build a complete ConflictGraph from raw scenario text.

    Runs 4 LLM calls in sequence:
    1. Extract parties (with interests, constraints, BATNAs)
    2. Extract issues and party positions
    3. Map relationships between parties
    4. Generate title and summary

    Args:
        scenario_text: Natural language description of the negotiation
        tier: Complexity tier (1-4), affects validation strictness

    Returns:
        Validated ConflictGraph ready for agent construction
    """
    scenario_id = f"scenario_{uuid.uuid4().hex[:8]}"

    print(f"\n{'='*60}")
    print(f"BUILDING CONFLICT GRAPH")
    print(f"{'='*60}")

    # --- Pass 1: Extract parties ---
    print("\n[1/4] Extracting parties, interests, constraints, BATNAs...")
    parties = extract_entities(scenario_text)
    print(f"       Found {len(parties)} parties:")
    for p in parties:
        print(f"       - {p.name} ({p.role}): {len(p.interests)} interests, {len(p.constraints)} constraints")

    # --- Pass 2: Extract issues and positions ---
    print("\n[2/4] Extracting negotiable issues and positions...")
    issues, position_map = extract_issues(scenario_text, parties)
    print(f"       Found {len(issues)} issues:")
    for i in issues:
        range_str = f" [{i.range_low} - {i.range_high}]" if i.divisible and i.range_low is not None else ""
        print(f"       - {i.description}{range_str}")

    # Apply positions and reservation points to parties
    for party in parties:
        if party.id in position_map:
            party_positions = position_map[party.id]
            for issue_id, vals in party_positions.items():
                if isinstance(vals, dict):
                    if "desired" in vals:
                        party.positions[issue_id] = vals["desired"]
                    if "reservation" in vals:
                        party.reservation_points[issue_id] = vals["reservation"]

    # --- Pass 3: Extract relationships ---
    print("\n[3/4] Mapping relationships between parties...")
    relationships, context, time_pressure = extract_relationships(scenario_text, parties)
    print(f"       Found {len(relationships)} relationships:")
    for r in relationships:
        print(f"       - {r.party_a_id} <-> {r.party_b_id}: {r.type.value} (trust: {r.trust_level})")

    # --- Pass 4: Generate title and summary ---
    print("\n[4/4] Generating scenario summary...")
    graph_data = {
        "parties": [p.model_dump() for p in parties],
        "issues": [i.model_dump() for i in issues],
        "relationships": [r.model_dump() for r in relationships],
        "context": context,
    }
    summary_result = call_llm(
        prompt_key="graph_summary",
        variables={"graph_json": json.dumps(graph_data, indent=2, default=str)},
    )
    title = summary_result.get("title", "Untitled Negotiation")
    summary = summary_result.get("summary", "")

    # --- Assemble the graph ---
    graph = ConflictGraph(
        id=scenario_id,
        title=title,
        summary=summary,
        parties=parties,
        issues=issues,
        relationships=relationships,
        context=context,
        time_pressure=time_pressure,
        tier=tier,
    )

    # --- Validate ---
    print(f"\n{'='*60}")
    print(f"VALIDATION")
    print(f"{'='*60}")
    warnings = validate_graph(graph)
    if warnings:
        print(f"\n⚠ {len(warnings)} warnings:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\n✓ Graph is complete and valid!")

    # --- Summary output ---
    print(f"\n{'='*60}")
    print(f"CONFLICT GRAPH: {graph.title}")
    print(f"{'='*60}")
    print(f"Summary: {graph.summary}")
    print(f"Parties: {len(graph.parties)}")
    print(f"Issues: {len(graph.issues)}")
    print(f"Relationships: {len(graph.relationships)}")
    print(f"Time Pressure: {graph.time_pressure}")
    print(f"Tier: {graph.tier}")
    print(f"ID: {graph.id}")

    return graph