"""
Test the Conflict Graph Extractor with a startup equity split scenario.

Usage:
    1. Create .env file with: OPENAI_API_KEY=sk-your-key-here
    2. Run: python test_ingestion.py
"""

import json
from Ingestion.graph_builder import build_conflict_graph


SCENARIO = """
Three co-founders are splitting equity for their AI startup called NeuralForge.

Alice is the CEO. She came up with the original idea 8 months ago, has been working 
full-time for 6 months, and brought in the initial $50K from her savings. She believes 
she deserves the largest share because it was her vision and her money that got things 
started. She has a competing job offer from Google paying $200K/year that she's 
considering if the equity split doesn't feel fair.

Bob is the CTO. He's a brilliant engineer who built the entire MVP in 3 months. He 
joined 4 months ago and has been working full-time since. He hasn't put in any money 
but his technical skills are irreplaceable - without him, there's no product. He 
recently got approached by a well-funded competitor offering him a co-founder role 
with 30% equity. He tends to avoid conflict but gets very frustrated when he feels 
his technical contributions are undervalued.

Carol is the COO. She joined 2 months ago, part-time, handling business development 
and has already secured two pilot customers and a warm intro to a Series A investor. 
She's well-connected in the industry but hasn't committed full-time yet. She wants 
enough equity to justify going full-time but also wants a vesting schedule that 
protects everyone. She's the most diplomatic of the three but has a hard floor of 
20% or she walks.

They need to agree on: equity percentages, vesting schedule (cliff and duration), 
what happens if someone leaves early, and whether Alice's $50K investment should be 
treated as equity or a convertible note.
"""


if __name__ == "__main__":
    # Build the conflict graph
    graph = build_conflict_graph(SCENARIO, tier=2)

    # Save the full graph as JSON for inspection
    output = graph.model_dump(mode="json")
    with open("conflict_graph_output.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n\nFull graph saved to: conflict_graph_output.json")
    print("Inspect it to see what the LLM extracted!")