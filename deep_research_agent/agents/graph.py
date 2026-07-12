from langgraph.graph import END, StateGraph

from deep_research_agent.agents.nodes import NodeContext
from deep_research_agent.schema import AgentState


def build_graph(context: NodeContext):
    graph = StateGraph(AgentState)
    graph.add_node("planner", context.planner)
    graph.add_node("retrieve", context.retrieve)
    graph.add_node("rerank", context.rerank)
    graph.add_node("synthesize", context.synthesize)
    graph.add_node("critique", context.critique)
    graph.add_node("finalize", context.finalize)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "synthesize")
    graph.add_edge("synthesize", "critique")
    graph.add_conditional_edges(
        "critique",
        context.should_revise,
        {
            "revise": "synthesize",
            "finalize": "finalize",
        },
    )
    graph.add_edge("finalize", END)
    return graph.compile()
