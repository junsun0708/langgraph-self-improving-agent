# Testing Guide

## 1. 환경 준비

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 2. Mock 모드 검증 (API 키 불필요)

```bash
# 기본 예제 실행
python -m app.main --example

# 직접 task 지정
python -m app.main "FastAPI + RAG 파이프라인 한 페이지 요약"

# JSON 출력
python -m app.main --example --json
```

**기대 출력**: 회차별 score 가 0.45 → 0.62 → 0.78 → ... 로 단조 증가, threshold (0.80) 도달 시 finalizer 진입.

## 3. 그래프 시각화

```bash
python -m app.main --mermaid
# → docs/graph.mmd 생성됨 + stdout 출력
```

생성된 `graph.mmd` 를 https://mermaid.live 에 붙여넣어 그래프 확인.

## 4. pytest

```bash
pytest -v
```

검증 항목:
- 그래프 컴파일/실행 정상
- threshold 도달 시 종료
- max_iterations 강제 종료
- Conditional Edge 라우팅 (3 경로)
- Score 파싱 (`SCORE: 0.85`, `SCORE=0.42`, `75`)
- Tool 동작 (`quality_metrics`, `keyword_check`)
- State `history` 누적 (Annotated reducer)

## 5. Ollama 모드 (옵션, 로컬 LLM)

```bash
# 사전: Ollama 설치 + 모델 풀
ollama pull llama3.2:3b

# 의존성 추가
pip install langchain-ollama

# 환경변수 변경
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=llama3.2:3b

python -m app.main --example
```

## 6. Anthropic 모드 (옵션)

```bash
pip install langchain-anthropic
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-haiku-4-5
python -m app.main --example
```

## 7. 파라미터 튜닝

`.env` 또는 환경변수로:

| 변수 | 기본값 | 효과 |
|---|---|---|
| `QUALITY_THRESHOLD` | 0.80 | 합격 점수 (높일수록 더 많이 반복) |
| `MAX_ITERATIONS` | 5 | 강제 종료 회차 |
| `RECURSION_LIMIT` | 15 | LangGraph 안전장치 |

## 8. 트러블슈팅

| 증상 | 원인 | 해결 |
|---|---|---|
| `ImportError: langgraph` | 의존성 미설치 | `pip install -r requirements.txt` |
| Ollama 모드인데 mock 으로 폴백 | `langchain-ollama` 미설치 또는 서버 미기동 | `pip install langchain-ollama` + `ollama serve` |
| score 가 항상 0.5 | LLM 응답에 `SCORE:` 미포함 | system prompt 가 정상 적용됐는지 확인 |
| RecursionError | 임계치 너무 높음 | `QUALITY_THRESHOLD` 낮추거나 `MAX_ITERATIONS` 줄이기 |
