# Self-Improving Agent (LangGraph + LangChain)

> Worker → Critic → Improver 자율 개선 루프를 **LangGraph `StateGraph` + Conditional Edge** 패턴으로 구현한 참조 구현 (reference implementation).
> 반복적 개선 패턴(한 번의 호출 → 반복 호출)을 LangGraph 그래프 1급 객체로 모델링한다.

## 개요

본 프로젝트는 LangGraph 의 핵심 패턴을 그래프 토폴로지 수준에서 구현한 예제다.

1. **LangGraph 핵심 패턴** — `StateGraph(TypedDict)` + `START/END` + 4 노드 + `add_conditional_edges` + Recursion Limit + `Annotated[list, add]` reducer 로 history 누적
2. **LangChain 통합** — `ChatPromptTemplate` 3종 + LCEL 파이프 (`prompt | llm | StrOutputParser`) + `@tool` 데코레이터 2종 + `BaseChatModel` 커스텀 구현 (Mock)
3. **Provider 추상화** — Anthropic / Ollama / Mock 3-way 환경변수 스위칭, 초기화 실패 시 mock 자동 폴백 (즉시 동작 보장)
4. **자율 개선 루프** — Critic 의 score 가 임계치를 넘거나 max iteration 에 도달할 때까지 그래프 내부에서 자율 반복
5. **테스트** — pytest 10건으로 conditional edge / state reducer / score 파싱 / 종료조건 검증

## 빠른 시작

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.main --example
```

API 키 / Ollama 없이도 즉시 동작 (Mock 모드 기본).

## 그래프 구조

```
START → worker → critic → ├─(score >= threshold or iter >= max)→ finalizer → END
                          └─(else)→ improver ↺ critic
```

상세: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
검증: [docs/TESTING.md](docs/TESTING.md)
비개발자 가이드: [docs/GUIDE.md](docs/GUIDE.md)

## 폴더 구조

```
.
├── app/
│   ├── state.py     # TypedDict State (Annotated reducer 포함)
│   ├── llm.py       # Provider 추상화 (Anthropic/Ollama/Mock)
│   ├── tools.py     # LangChain @tool (quality_metrics, keyword_check)
│   ├── nodes.py     # 4개 Node + Conditional Edge 라우터
│   ├── graph.py     # StateGraph 정의 + mermaid 렌더
│   └── main.py      # CLI 진입점
├── tests/           # pytest 10건
├── examples/        # task 예시
├── docs/
│   ├── ARCHITECTURE.md
│   ├── TESTING.md
│   └── GUIDE.md
├── .env.example
├── requirements.txt
├── Makefile
└── README.md
```

## 주요 명령

```bash
make install        # 의존성 설치
make run-example    # 기본 task 실행
make test           # pytest 실행
make mermaid        # docs/graph.mmd 생성
make run TASK="..."  # 임의 task 실행
```

## Provider 전환

```bash
# Mock (기본, 즉시 동작)
LLM_PROVIDER=mock python -m app.main --example

# Ollama (로컬 무료 LLM)
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b python -m app.main --example

# Anthropic Claude (API key 필요)
LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-... python -m app.main --example
```

## 설계 특징

- **그래프 토폴로지 명시화** — LLM 호출 시퀀스가 아닌 `StateGraph` 로 분기/루프/종료조건을 1급 객체로 표현
- **Conditional Edge + Recursion Limit** — 임계치 기반 자율 종료 패턴을 LangGraph idiomatic 하게 구현
- **State Reducer (`Annotated[list, add]`)** — LangGraph 의 reducer 기능으로 history 자동 누적

## 라이선스

MIT
