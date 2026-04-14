"""
Test Stage 2: Agent Construction Pipeline

Loads the conflict graph from Stage 1 and generates agent personas.

Usage:
    1. Make sure you've already run test_ingestion.py (Stage 1)
    2. Run: python test_agents.py
"""

import json
from config.schemas import ConflictGraph
from agents.persona_generator import generate_personas


if __name__ == "__main__":
    # Load the conflict graph from Stage 1
    try:
        with open("conflict_graph_output.json") as f:
            data = json.load(f)
        graph = ConflictGraph(**data)
        print(f"Loaded conflict graph: {graph.title}")
    except FileNotFoundError:
        print("ERROR: conflict_graph_output.json not found!")
        print("Run test_ingestion.py first to generate the conflict graph.")
        exit(1)

    # Generate personas
    personas = generate_personas(graph)

    # Save full personas as JSON
    output = [p.model_dump(mode="json") for p in personas]
    with open("agent_personas_output.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Print the system prompts (this is what the LLM sees during simulation)
    print(f"\n\n{'='*60}")
    print("AGENT SYSTEM PROMPTS (what the LLM sees)")
    print(f"{'='*60}")
    for persona in personas:
        print(f"\n{'─'*60}")
        print(f"AGENT: {persona.name} ({persona.role})")
        print(f"{'─'*60}")
        print(persona.system_prompt)

    print(f"\n\nFull personas saved to: agent_personas_output.json")