# Architecture

## 개요

**Self-Improving Agent Graph** — 단일 LLM 호출이 아닌 *Worker → Critic → Improver* 의 반복 루프를 LangGraph 의 `StateGraph` + `Conditional Edge` 로 표현. 품질 점수 (`score`) 가 임계치를 넘거나 최대 회차에 도달할 때까지 자율 개선한다.

반복적 개선 패턴(한 번의 호출 → 조건부 반복 호출)을 LangGraph 그래프 1급 객체로 모델링한 구조다.

## 그래프 구조

```mermaid
flowchart TD
    START([START]) --> worker[Worker<br/>초안 생성]
    worker --> critic[Critic<br/>score 산출 + critique]
    critic -->|score >= threshold<br/>or iter >= max| finalizer[Finalizer]
    critic -->|score < threshold| improver[Improver<br/>피드백 반영 재작성]
    improver --> critic
    finalizer --> END([END])
```

## State Schema (`app/state.py`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `task` | str | 사용자 입력 (불변) |
| `draft` | str | 현재 초안 |
| `critique` | str | Critic 의 최신 비평 |
| `score` | float | 0.0~1.0 품질 점수 (Critic + Tool 휴리스틱 blended) |
| `iteration` | int | 개선 회차 |
| `threshold` | float | 합격 임계치 |
| `max_iterations` | int | 강제 종료 회차 |
| `history` | list[dict] | **Annotated reducer (`operator.add`)** 로 노드마다 누적 |
| `final` | str | Finalizer 가 확정한 결과 |
| `provider` | str | 사용된 LLM provider 식별자 |

## Node 책임

| Node | LCEL 체인 | 출력 |
|---|---|---|
| `worker_node` | `WORKER_PROMPT \| llm \| StrOutputParser()` | 초기 draft |
| `critic_node` | `CRITIC_PROMPT \| llm \| StrOutputParser()` + `quality_metrics` Tool | critique + blended score |
| `improver_node` | `IMPROVER_PROMPT \| llm \| StrOutputParser()` | 개선 draft, iteration+1 |
| `finalizer_node` | (LLM 호출 X) | `final` 필드 확정 |

## Conditional Edge

```python
def route_after_critic(state) -> Literal["improver", "finalizer"]:
    if state["score"] >= state["threshold"]: return "finalizer"
    if state["iteration"] >= state["max_iterations"]: return "finalizer"
    return "improver"
```

`add_conditional_edges("critic", route_after_critic, {...})` 로 LangGraph 에 연결.

## LangChain 통합 포인트

1. **Prompt Template** — `ChatPromptTemplate.from_messages([...])` 3종 (worker/critic/improver)
2. **LCEL** — `prompt | llm | StrOutputParser()` 파이프
3. **Tools** — `@tool` 데코레이터 (`quality_metrics`, `keyword_check`)
4. **BaseChatModel** — Anthropic / Ollama / Mock 을 단일 인터페이스로 통일

## 안전장치

- **Recursion Limit** — `app.invoke(state, config={"recursion_limit": 15})`
- **Max Iterations** — State 자체에 한계 (Critic 직후 분기 시 검사)
- **Fallback Score** — Critic 응답 파싱 실패 시 0.5
- **Provider Fallback** — Anthropic/Ollama 초기화 실패 → mock 자동 폴백

## 확장 포인트

- Critic Tool 을 외부 평가 모델 (예: Reranker) 로 교체
- Worker 를 RAG retriever 와 결합 (벡터 DB 연동)
- Human-in-the-Loop: `interrupt_before=["improver"]` 옵션화
- 병렬 Critic (Style/Fact/Tone) → Synthesizer 패턴으로 확장
