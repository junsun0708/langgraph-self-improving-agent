"""LLM Provider 추상화.

3가지 백엔드 지원:
1. mock     - API key/네트워크 없이 동작. 결정론적 응답 + 점진적 품질 상승
2. ollama   - 로컬 Ollama (무료, 오프라인)
3. anthropic - Claude API (옵션)

LangChain BaseChatModel 인터페이스로 통일하여 LCEL 체인에 그대로 투입.
"""
from __future__ import annotations

import os
import re
from typing import Any, Iterator, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class MockChatModel(BaseChatModel):
    """결정론적 Mock LLM.

    데모/테스트용: API 키 없이도 그래프 동작 검증 가능.
    - Worker 호출 시: task 기반 초안 생성 (회차마다 길이/디테일 증가)
    - Critic 호출 시: score 를 회차에 따라 점진 증가시켜 self-improving 패턴 시연
    - Improver 호출 시: 직전 critique 반영한 개선 초안 반환
    """

    quality_curve: List[float] = [0.45, 0.62, 0.78, 0.86, 0.93]

    @property
    def _llm_type(self) -> str:
        return "mock-self-improving"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(getattr(m, "content", "") for m in messages)
        text = self._route(prompt_text)
        msg = AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _route(self, prompt: str) -> str:
        """노드 구분: human turn 의 마지막 지시문으로 결정.

        Critic 은 'CRITIQUE:' 가 prompt 에 *없고* '비평하라' 가 *있는* 패턴.
        Improver 는 'CRITIQUE:' 가 prompt 에 *있는* 패턴 (이전 critique 주입).
        Worker 는 둘 다 없음.
        """
        iteration = self._extract_iteration(prompt)

        is_improver = "CRITIQUE:" in prompt and "개선된 초안" in prompt
        is_critic = "비평하라" in prompt and not is_improver

        if is_critic:
            idx = min(iteration, len(self.quality_curve) - 1)
            score = self.quality_curve[idx]
            issues = self._issues_for(iteration)
            return (
                f"SCORE: {score:.2f}\n"
                f"ISSUES:\n{issues}\n"
                f"VERDICT: {'PASS' if score >= 0.80 else 'NEEDS_IMPROVEMENT'}"
            )

        if is_improver:
            return self._improved_draft(prompt, iteration)

        # default: worker
        return self._initial_draft(prompt)

    @staticmethod
    def _extract_iteration(prompt: str) -> int:
        m = re.search(r"iteration[=:\s]+(\d+)", prompt, re.IGNORECASE)
        if m:
            return int(m.group(1))
        m = re.search(r"회차[=:\s]+(\d+)", prompt)
        if m:
            return int(m.group(1))
        return 0

    @staticmethod
    def _initial_draft(prompt: str) -> str:
        m = re.search(r"TASK:\s*(.+?)(?:\n|$)", prompt, re.DOTALL)
        task = (m.group(1).strip() if m else "주어진 작업")[:120]
        return (
            f"[초안 v1] {task}\n"
            f"- 핵심 요지: 기본 골격을 잡고 주요 항목 3개를 나열한다.\n"
            f"- 항목 1: 배경\n- 항목 2: 접근\n- 항목 3: 기대 효과"
        )

    @staticmethod
    def _issues_for(iteration: int) -> str:
        pools = [
            "- 근거 부족\n- 구조 단조로움\n- 정량 지표 누락",
            "- 정량 지표 일부 추가 필요\n- 비교군 부재",
            "- 미세 표현 다듬기\n- 결론 강조 부족",
            "- 사소한 어휘 개선",
            "- 거의 없음",
        ]
        return pools[min(iteration, len(pools) - 1)]

    @staticmethod
    def _improved_draft(prompt: str, iteration: int) -> str:
        version = iteration + 2
        return (
            f"[초안 v{version}] (Critic 피드백 반영)\n"
            f"- 배경: 정량 데이터 1개 추가 (예: 처리량 +{30 + iteration * 12}%)\n"
            f"- 접근: 단계별 흐름 명시 (수집 → 분석 → 검증)\n"
            f"- 기대 효과: 베이스라인 대비 {2 ** (iteration + 1)}x 개선\n"
            f"- 비교군: 수동 처리 vs 자동 처리 표 추가"
        )

    def _stream(self, *args, **kwargs) -> Iterator[ChatGeneration]:  # pragma: no cover
        raise NotImplementedError("Mock 모델은 stream 미지원")


def get_llm() -> BaseChatModel:
    """환경변수 LLM_PROVIDER 에 따라 LLM 반환.

    실패/미설정 시 MockChatModel 로 폴백 → 데모 즉시 동작 보장.
    """
    provider = os.getenv("LLM_PROVIDER", "mock").lower().strip()

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic  # type: ignore

            model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
            return ChatAnthropic(model=model, temperature=0.2)
        except Exception as exc:  # noqa: BLE001
            print(f"[llm] Anthropic 초기화 실패 → mock 으로 폴백: {exc}")
            return MockChatModel()

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama  # type: ignore

            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
            return ChatOllama(model=model, base_url=base_url, temperature=0.2)
        except Exception as exc:  # noqa: BLE001
            print(f"[llm] Ollama 초기화 실패 → mock 으로 폴백: {exc}")
            return MockChatModel()

    return MockChatModel()


def provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "mock").lower().strip()
