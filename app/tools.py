"""LangChain Tool 정의.

Critic 노드에서 정량 점수를 보조 산출하기 위한 휴리스틱 Tool.
실무에선 외부 검색·DB·평가모델 호출로 확장 가능 (인터페이스만 유지).
"""
from __future__ import annotations

import re
from typing import Dict

from langchain_core.tools import tool


@tool
def quality_metrics(text: str) -> Dict[str, float]:
    """초안 텍스트의 휴리스틱 품질 지표 산출.

    Returns:
        dict with keys: length_score, structure_score, evidence_score, total
    """
    if not text:
        return {"length_score": 0.0, "structure_score": 0.0, "evidence_score": 0.0, "total": 0.0}

    length_score = min(len(text) / 400.0, 1.0)

    bullets = len(re.findall(r"(?m)^\s*[-*•]", text))
    structure_score = min(bullets / 5.0, 1.0)

    evidence_hits = len(re.findall(r"\d+(?:\.\d+)?\s*(?:%|x|배|건|개)", text))
    evidence_score = min(evidence_hits / 4.0, 1.0)

    total = round(0.3 * length_score + 0.3 * structure_score + 0.4 * evidence_score, 3)
    return {
        "length_score": round(length_score, 3),
        "structure_score": round(structure_score, 3),
        "evidence_score": round(evidence_score, 3),
        "total": total,
    }


@tool
def keyword_check(text: str, required: str) -> Dict[str, bool]:
    """필수 키워드 포함 여부 검증 Tool.

    Args:
        text: 검사 대상
        required: 콤마 구분 키워드 목록 (예: "배경,접근,효과")
    """
    keywords = [k.strip() for k in required.split(",") if k.strip()]
    return {k: (k in text) for k in keywords}


TOOLS = [quality_metrics, keyword_check]
