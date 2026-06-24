"""LangGraph State 정의.

State 는 그래프 노드 간 공유되는 단일 dict.
LangGraph 가 각 노드의 반환값을 자동 병합 (Reducer 지원).
"""
from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict


class TaskState(TypedDict, total=False):
    """Self-Improving Agent 의 작업 상태.

    필드별 역할:
    - task: 사용자 입력 (변경 X)
    - draft: Worker 가 생성한 현재 초안
    - critique: Critic 의 최신 비평
    - score: Critic 이 매긴 품질 점수 (0.0~1.0)
    - iteration: 현재 개선 회차
    - max_iterations: 최대 반복 한계
    - threshold: 합격 임계치
    - history: 회차별 (draft, score, critique) 누적 (Annotated reducer)
    - final: 최종 결과 (완료 시)
    - provider: 사용된 LLM provider 식별자
    """

    task: str
    draft: str
    critique: str
    score: float
    iteration: int
    max_iterations: int
    threshold: float
    history: Annotated[list[dict], add]
    final: str
    provider: str
