"""실행 진입점.

사용 예:
    python -m app.main "마이크로서비스 아키텍처 한 페이지 요약"
    python -m app.main --example
    python -m app.main --mermaid
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001
    pass

from .graph import build_graph, render_mermaid


DEFAULT_TASK = (
    "LangGraph 기반 Self-Improving Agent 패턴에 대해 "
    "배경, 접근, 기대 효과를 정량 지표 포함하여 한 페이지 요약하라."
)


def _initial_state(task: str) -> dict:
    return {
        "task": task,
        "iteration": 0,
        "threshold": float(os.getenv("QUALITY_THRESHOLD", "0.80")),
        "max_iterations": int(os.getenv("MAX_ITERATIONS", "5")),
        "history": [],
    }


def run(task: str, verbose: bool = True) -> dict:
    app = build_graph()
    recursion_limit = int(os.getenv("RECURSION_LIMIT", "15"))
    state = _initial_state(task)

    if verbose:
        print(f"\n=== Self-Improving Agent ===")
        print(f"provider: {os.getenv('LLM_PROVIDER', 'mock')}")
        print(f"threshold: {state['threshold']} | max_iter: {state['max_iterations']}")
        print(f"task: {task}\n")

    result = app.invoke(state, config={"recursion_limit": recursion_limit})

    if verbose:
        _print_summary(result)
    return result


def _print_summary(result: dict) -> None:
    print("\n--- 회차별 진행 ---")
    for ev in result.get("history", []):
        stage = ev.get("stage")
        it = ev.get("iteration")
        if stage == "critic":
            print(f"  [iter {it}] critic score={ev.get('score'):.3f}")
        elif stage == "improver":
            print(f"  [iter {it}] improver -> 신규 draft 생성")
        elif stage == "worker":
            print(f"  [iter {it}] worker  -> 초기 draft 생성")
        elif stage == "finalizer":
            print(f"  [iter {it}] finalizer (최종 score={ev.get('score'):.3f})")

    print("\n--- 최종 결과 ---")
    print(result.get("final", "(없음)"))
    print("\n--- 최종 score / iterations ---")
    print(f"score={result.get('score'):.3f}  iterations={result.get('iteration')}")


def _write_mermaid() -> None:
    mmd = render_mermaid()
    out = Path(__file__).resolve().parents[1] / "docs" / "graph.mmd"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(mmd, encoding="utf-8")
    print(f"Mermaid 저장: {out}")
    print(mmd)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Self-Improving Agent (LangGraph)")
    p.add_argument("task", nargs="?", help="작업 지시문")
    p.add_argument("--example", action="store_true", help="예제 task 로 실행")
    p.add_argument("--mermaid", action="store_true", help="그래프 mermaid 출력")
    p.add_argument("--json", action="store_true", help="결과를 JSON 으로 stdout 출력")
    args = p.parse_args(argv)

    if args.mermaid:
        _write_mermaid()
        return 0

    task = args.task or (DEFAULT_TASK if args.example else None)
    if not task:
        p.print_help()
        return 1

    result = run(task, verbose=not args.json)
    if args.json:
        slim = {
            "task": result.get("task"),
            "final": result.get("final"),
            "score": result.get("score"),
            "iteration": result.get("iteration"),
            "provider": result.get("provider"),
        }
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
