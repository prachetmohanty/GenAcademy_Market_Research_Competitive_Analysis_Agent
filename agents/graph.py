"""
Orchestrator -- builds the LangGraph StateGraph that chains every agent.

Pattern: sequential multi-agent pipeline (per the assignment's framework,
this is a ReAct-free, deterministic control flow -- appropriate here because
the steps are not exploratory/branching, they're a fixed research workflow:
resolve -> fetch -> analyze -> synthesize. Each node is independently
testable and individually fault-tolerant; see agents/state.py for the
graceful-degradation design.)

Graph shape:

  resolve_company
        |
        v
  fetch_fundamentals --> discover_competitors --> fetch_competitor_data
        |                                                  |
        v                                                  v
  fetch_price_history --> compute_forecast          fetch_news --> analyze_sentiment
        |                       |                          |              |
        +-----------+-----------+--------------------------+--------------+
                    v
            generate_swot --> generate_pros_cons --> generate_forecast_commentary
                    |
                    v
            generate_executive_summary --> compile_report --> END

LangGraph executes nodes in the order edges are added; because this graph has
no branching/cycles, a plain linear chain is enough to express it. The
"parallel-looking" fan-out in the diagram above is conceptual grouping for
readability -- the actual graph below is linear, which keeps state merging
simple and avoids race conditions between nodes that all touch `errors`/
`warnings`.
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents.analysis_agent import generate_pros_cons_node, generate_swot_node
from agents.data_agent import (
    compute_forecast_node,
    discover_competitors_node,
    fetch_competitor_data_node,
    fetch_fundamentals_node,
    fetch_price_history_node,
)
from agents.forecast_agent import generate_forecast_commentary_node
from agents.news_agent import analyze_sentiment_node, fetch_news_node
from agents.report_agent import compile_report_node, generate_executive_summary_node
from agents.resolver_agent import resolve_company_node
from agents.state import AgentState


def _resolution_ok(state: AgentState) -> str:
    """Conditional edge: stop early (skip straight to report) if the
    resolver couldn't find a ticker at all -- there is nothing useful for
    downstream nodes to do."""
    return "continue" if state.get("ticker") else "abort"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("resolve_company", resolve_company_node)
    graph.add_node("fetch_fundamentals", fetch_fundamentals_node)
    graph.add_node("discover_competitors", discover_competitors_node)
    graph.add_node("fetch_competitor_data", fetch_competitor_data_node)
    graph.add_node("fetch_price_history", fetch_price_history_node)
    graph.add_node("compute_forecast", compute_forecast_node)
    graph.add_node("fetch_news", fetch_news_node)
    graph.add_node("analyze_sentiment", analyze_sentiment_node)
    graph.add_node("generate_swot", generate_swot_node)
    graph.add_node("generate_pros_cons", generate_pros_cons_node)
    graph.add_node("generate_forecast_commentary", generate_forecast_commentary_node)
    graph.add_node("generate_executive_summary", generate_executive_summary_node)
    graph.add_node("compile_report", compile_report_node)

    graph.set_entry_point("resolve_company")
    graph.add_conditional_edges(
        "resolve_company",
        _resolution_ok,
        {"continue": "fetch_fundamentals", "abort": "compile_report"},
    )

    graph.add_edge("fetch_fundamentals", "discover_competitors")
    graph.add_edge("discover_competitors", "fetch_competitor_data")
    graph.add_edge("fetch_competitor_data", "fetch_price_history")
    graph.add_edge("fetch_price_history", "compute_forecast")
    graph.add_edge("compute_forecast", "fetch_news")
    graph.add_edge("fetch_news", "analyze_sentiment")
    graph.add_edge("analyze_sentiment", "generate_swot")
    graph.add_edge("generate_swot", "generate_pros_cons")
    graph.add_edge("generate_pros_cons", "generate_forecast_commentary")
    graph.add_edge("generate_forecast_commentary", "generate_executive_summary")
    graph.add_edge("generate_executive_summary", "compile_report")
    graph.add_edge("compile_report", END)

    return graph.compile()


# Compiled once at import time; Streamlit reruns the module on each
# interaction so this avoids rebuilding the graph object every time.
compiled_graph = build_graph()


def run_pipeline(company_input: str, num_competitors: int = 4):
    """
    Runs the full pipeline and yields (node_name, state_snapshot) tuples as
    each node completes, so the UI can show live progress via st.status().
    Use compiled_graph.stream(...) directly if you don't need streaming.
    """
    initial_state: AgentState = {
        "company_input": company_input,
        "num_competitors": num_competitors,
        "errors": [],
        "warnings": [],
    }
    for update in compiled_graph.stream(initial_state, stream_mode="updates"):
        for node_name, partial_state in update.items():
            yield node_name, partial_state


def run_pipeline_sync(company_input: str, num_competitors: int = 4) -> AgentState:
    """Blocking convenience wrapper that returns only the final state."""
    initial_state: AgentState = {
        "company_input": company_input,
        "num_competitors": num_competitors,
        "errors": [],
        "warnings": [],
    }
    return compiled_graph.invoke(initial_state)
