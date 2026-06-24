"""LangGraph StateGraph 정의.

흐름:
    START → worker → critic → (conditional) ┬─ improver → critic ↺
                                            └─ finalizer → END

핵심 패턴:
- StateGraph(TaskState): 타입 안전 상태
- add_conditional_edges: Critic 결과 score 기반 분기
- Recursion limit: 무한 루프 방지 (config 로 주입)
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    critic_node,
    finalizer_node,
    improver_node,
    route_after_critic,
    worker_node,
)
from .state import TaskState


def build_graph():
    """Self-Improving Agent 그래프를 컴파일하여 반환."""
    graph = StateGraph(TaskState)

    # Nodes
    graph.add_node("worker", worker_node)
    graph.add_node("critic", critic_node)
    graph.add_node("improver", improver_node)
    graph.add_node("finalizer", finalizer_node)

    # Edges
    graph.add_edge(START, "worker")
    graph.add_edge("worker", "critic")

    # Conditional Edge: score >= threshold 또는 iteration >= max 면 finalizer 로
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "improver": "improver",
            "finalizer": "finalizer",
        },
    )

    graph.add_edge("improver", "critic")  # 루프 백
    graph.add_edge("finalizer", END)

    return graph.compile()


def render_mermaid() -> str:
    """그래프 구조를 Mermaid 문자열로 반환 (LangGraph 내장)."""
    app = build_graph()
    try:
        return app.get_graph().draw_mermaid()
    except Exception:
        return (
            "graph TD\n"
            "    START --> worker\n"
            "    worker --> critic\n"
            "    critic -->|score<threshold| improver\n"
            "    critic -->|score>=threshold or max| finalizer\n"
            "    improver --> critic\n"
            "    finalizer --> END\n"
        )
