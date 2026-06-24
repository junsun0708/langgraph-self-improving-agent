"""LangGraph Node 함수 모음.

각 노드는 TaskState 부분 dict 를 반환하면, LangGraph 가 자동 병합한다.
Worker / Critic / Improver / Finalizer 4개 노드 + Conditional Edge 라우터.
"""
from __future__ import annotations

import re
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .llm import get_llm, provider_name
from .state import TaskState
from .tools import quality_metrics


# ---------- Prompt Templates (LangChain) ----------

WORKER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "당신은 간결하고 구조화된 초안을 작성하는 Worker 에이전트다. "
            "응답은 한국어, 불릿 위주, 5~10줄.",
        ),
        ("human", "TASK: {task}\niteration: {iteration}\n위 작업의 초안을 작성하라."),
    ]
)

CRITIC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "당신은 Critic 에이전트다. 주어진 초안을 0.0~1.0 점수로 평가하고 "
            "개선 포인트를 bullet 로 제시하라. 출력 첫 줄은 반드시 'SCORE: <0.0~1.0>' 형식.",
        ),
        (
            "human",
            "TASK: {task}\nDRAFT:\n{draft}\niteration: {iteration}\n"
            "위 초안을 비평하라. 정량지표·구조·근거 3축 기준.",
        ),
    ]
)

IMPROVER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "당신은 Improver 에이전트다. Critic 의 지적을 반영하여 초안을 개선하라. "
            "기존 좋은 부분은 유지, 약점만 수정.",
        ),
        (
            "human",
            "TASK: {task}\nPREV_DRAFT:\n{draft}\nCRITIQUE:\n{critique}\n"
            "iteration: {iteration}\n개선된 초안을 작성하라.",
        ),
    ]
)


# ---------- Node Implementations ----------


def worker_node(state: TaskState) -> TaskState:
    """초기 초안 생성 (1회만 호출되는 진입 노드)."""
    llm = get_llm()
    chain = WORKER_PROMPT | llm | StrOutputParser()  # LCEL
    draft = chain.invoke({"task": state["task"], "iteration": 0})
    return {
        "draft": draft,
        "iteration": 0,
        "provider": provider_name(),
        "history": [{"stage": "worker", "iteration": 0, "draft": draft}],
    }


def critic_node(state: TaskState) -> TaskState:
    """초안을 비평하고 score 산출."""
    llm = get_llm()
    chain = CRITIC_PROMPT | llm | StrOutputParser()
    iteration = state.get("iteration", 0)
    critique_text = chain.invoke(
        {
            "task": state["task"],
            "draft": state.get("draft", ""),
            "iteration": iteration,
        }
    )

    score = _parse_score(critique_text)
    # Tool 보강: 휴리스틱 점수와 평균
    metrics = quality_metrics.invoke({"text": state.get("draft", "")})
    blended = round(0.7 * score + 0.3 * metrics["total"], 3)

    return {
        "critique": critique_text,
        "score": blended,
        "history": [
            {
                "stage": "critic",
                "iteration": iteration,
                "score": blended,
                "metrics": metrics,
                "critique": critique_text,
            }
        ],
    }


def improver_node(state: TaskState) -> TaskState:
    """Critic 의 피드백을 반영해 초안 개선 + iteration 증가."""
    llm = get_llm()
    chain = IMPROVER_PROMPT | llm | StrOutputParser()
    iteration = state.get("iteration", 0) + 1
    improved = chain.invoke(
        {
            "task": state["task"],
            "draft": state.get("draft", ""),
            "critique": state.get("critique", ""),
            "iteration": iteration,
        }
    )
    return {
        "draft": improved,
        "iteration": iteration,
        "history": [{"stage": "improver", "iteration": iteration, "draft": improved}],
    }


def finalizer_node(state: TaskState) -> TaskState:
    """최종 결과를 final 필드로 확정."""
    return {
        "final": state.get("draft", ""),
        "history": [
            {
                "stage": "finalizer",
                "iteration": state.get("iteration", 0),
                "score": state.get("score", 0.0),
            }
        ],
    }


# ---------- Conditional Edge Router ----------


def route_after_critic(state: TaskState) -> Literal["improver", "finalizer"]:
    """Critic 이후 분기: 임계치 도달 또는 한계 회차 도달 시 종료."""
    score = state.get("score", 0.0)
    iteration = state.get("iteration", 0)
    threshold = state.get("threshold", 0.80)
    max_iter = state.get("max_iterations", 5)

    if score >= threshold:
        return "finalizer"
    if iteration >= max_iter:
        return "finalizer"
    return "improver"


# ---------- Helpers ----------


_SCORE_RE = re.compile(r"SCORE\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


def _parse_score(text: str) -> float:
    m = _SCORE_RE.search(text or "")
    if not m:
        return 0.5
    try:
        v = float(m.group(1))
    except ValueError:
        return 0.5
    if v > 1.0:
        v = v / 100.0 if v <= 100.0 else 1.0
    return max(0.0, min(1.0, v))
