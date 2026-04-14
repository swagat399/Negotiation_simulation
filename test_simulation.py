"""
Test Stage 3: Simulation Engine

Loads conflict graph + agent personas, then runs a full negotiation simulation.

Usage:
    1. Make sure you've run test_ingestion.py (Stage 1) and test_agents.py (Stage 2)
    2. Run: python test_simulation.py
"""

import json
from config.schemas import ConflictGraph, AgentPersona
from simulation.orchestrator import SimulationOrchestrator


if __name__ == "__main__":
    # Load conflict graph from Stage 1
    try:
        with open("conflict_graph_output.json") as f:
            graph = ConflictGraph(**json.load(f))
        print(f"Loaded conflict graph: {graph.title}")
    except FileNotFoundError:
        print("ERROR: Run test_ingestion.py first!")
        exit(1)

    # Load personas from Stage 2
    try:
        with open("agent_personas_output.json") as f:
            personas_data = json.load(f)
        personas = [AgentPersona(**p) for p in personas_data]
        print(f"Loaded {len(personas)} agent personas")
    except FileNotFoundError:
        print("ERROR: Run test_agents.py first!")
        exit(1)

    # Run the simulation
    print(f"\nStarting negotiation simulation...")
    print(f"Scenario: {graph.title}")
    print(f"Agents: {', '.join(p.name for p in personas)}")
    print(f"Rounds: 8")

    orchestrator = SimulationOrchestrator(
        graph=graph,
        personas=personas,
        num_rounds=15,
    )

    result = orchestrator.run()

    # Save full result
    output = result.model_dump(mode="json")
    with open("simulation_result.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Print final summary
    print(f"\n\n{'='*60}")
    print(f"FINAL RESULT")
    print(f"{'='*60}")
    print(f"Rounds played: {result.total_rounds}")
    print(f"Agreement reached: {result.agreement_reached}")
    print(f"Termination reason: {result.termination_reason}")

    if result.final_agreement:
        print(f"\nAgreed terms:")
        for issue, value in result.final_agreement.items():
            print(f"  {issue}: {value}")
    else:
        print(f"\nNo agreement. Each party falls back to their BATNA.")

    # Print round-by-round highlights
    print(f"\n{'='*60}")
    print(f"ROUND-BY-ROUND HIGHLIGHTS")
    print(f"{'='*60}")
    for rnd in result.rounds:
        print(f"\nRound {rnd.round_number}: {rnd.round_summary}")

    print(f"\n\nFull simulation saved to: simulation_result.json")