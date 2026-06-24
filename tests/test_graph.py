"""LangGraph 동작 검증 테스트.

Mock LLM 로 그래프 전체 흐름을 결정론적으로 검증한다.
"""
from __future__ import annotations

import os

import pytest

from app.graph import build_graph
from app.nodes import _parse_score, route_after_critic
from app.tools import keyword_check, quality_metrics


@pytest.fixture(autouse=True)
def _force_mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")


def _init(task: str = "테스트 작업", threshold: float = 0.80, max_iter: int = 5) -> dict:
    return {
        "task": task,
        "iteration": 0,
        "threshold": threshold,
        "max_iterations": max_iter,
        "history": [],
    }


def test_graph_compiles_and_runs():
    app = build_graph()
    result = app.invoke(_init(), config={"recursion_limit": 15})
    assert "final" in result
    assert result["final"]
    assert 0.0 <= result["score"] <= 1.0


def test_graph_terminates_when_threshold_reached():
    app = build_graph()
    result = app.invoke(_init(threshold=0.80), config={"recursion_limit": 15})
    # Mock curve [0.45, 0.62, 0.78, 0.86, ...] 이므로 임계 0.80 은 4회차 이내 도달
    assert result["iteration"] <= 4
    assert result["score"] >= 0.5  # blended 라 정확히 0.80 보장은 아니나 충분 상승


def test_graph_respects_max_iterations():
    """매우 높은 임계치 → max_iterations 에서 강제 종료."""
    app = build_graph()
    result = app.invoke(_init(threshold=1.5, max_iter=3), config={"recursion_limit": 20})
    assert result["iteration"] <= 3
    assert "final" in result


def test_route_after_critic_pass():
    state = {"score": 0.9, "iteration": 1, "threshold": 0.8, "max_iterations": 5}
    assert route_after_critic(state) == "finalizer"


def test_route_after_critic_continue():
    state = {"score": 0.5, "iteration": 1, "threshold": 0.8, "max_iterations": 5}
    assert route_after_critic(state) == "improver"


def test_route_after_critic_max_iter():
    state = {"score": 0.5, "iteration": 5, "threshold": 0.8, "max_iterations": 5}
    assert route_after_critic(state) == "finalizer"


def test_parse_score_variants():
    assert _parse_score("SCORE: 0.85\n...") == 0.85
    assert _parse_score("SCORE=0.42") == 0.42
    assert _parse_score("score:75") == 0.75
    assert _parse_score("garbage") == 0.5


def test_quality_metrics_tool():
    text = "- 항목1\n- 항목2\n- 항목3\n- 항목4\n- 항목5\n처리량 30% 향상, 2배 빠름"
    m = quality_metrics.invoke({"text": text})
    assert 0.0 <= m["total"] <= 1.0
    assert m["structure_score"] == 1.0
    assert m["evidence_score"] > 0


def test_keyword_check_tool():
    out = keyword_check.invoke({"text": "배경과 접근", "required": "배경,접근,결과"})
    assert out == {"배경": True, "접근": True, "결과": False}


def test_history_accumulates():
    app = build_graph()
    result = app.invoke(_init(), config={"recursion_limit": 15})
    stages = [ev["stage"] for ev in result["history"]]
    assert "worker" in stages
    assert "critic" in stages
    assert "finalizer" in stages
