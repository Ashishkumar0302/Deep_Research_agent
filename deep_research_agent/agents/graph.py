from deep_research_agent.agents.nodes import NodeContext
from deep_research_agent.schema import AgentState


def build_graph(context: NodeContext):
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return SimpleResearchGraph(context)

    graph = StateGraph(AgentState)
    graph.add_node("planner", context.planner)
    graph.add_node("retriever", context.retrieve)
    graph.add_node("researcher", context.research)
    graph.add_node("critic", context.critique)
    graph.add_node("verifier", context.verify)
    graph.add_node("synthesizer", context.synthesize)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "researcher")
    graph.add_edge("researcher", "critic")
    graph.add_edge("critic", "verifier")
    graph.add_edge("verifier", "synthesizer")
    graph.add_edge("synthesizer", END)
    return graph.compile()


class SimpleResearchGraph:
    """LangGraph-compatible fallback for a reliable first-day demo."""

    def __init__(self, context: NodeContext) -> None:
        self.steps = [
            context.planner,
            context.retrieve,
            context.research,
            context.critique,
            context.verify,
            context.synthesize,
        ]

    def invoke(self, state: AgentState) -> AgentState:
        current = dict(state)
        for step in self.steps:
            current.update(step(current))
        return current
