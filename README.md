# AI Customer Support Agent

Autonomous e-commerce support agent integrated with Medusa v1.

## Architecture

```
User → FastAPI → Security → Detection → Router → [RAG | Tools | Clarify | Escalate] → Response → Async Eval Log
```

| Layer | File | Responsibility |
|---|---|---|
| Medusa Client | `backend/medusa/client.py` | Only file that talks to Medusa |
| Conversation Manager | `backend/conversation/manager.py` | Session state, entity persistence |
| Detector | `backend/detection/detector.py` | Regex + LLM intent/entity (1 call) |
| Security | `backend/security/validator.py` | Prompt injection, input sanitization |
| Router | `backend/routing/router.py` | Pure deterministic routing |
| RAG Pipeline | `backend/rag/pipeline.py` | Policy/product Q&A |
| Tool Executor | `backend/tools/executor.py` | Medusa API execution with auth + retry |
| Execution Plans | `backend/tools/plans.py` | Multi-step deterministic workflows |
| Response Generator | `backend/response/generator.py` | Natural customer-facing responses |
| Escalation Manager | `backend/escalation/manager.py` | Support ticket creation |
| Eval Logger | `backend/evaluation/logger.py` | Async metrics collection |

---

## Setup

### 1. Start Medusa v1

```bash
npx create-medusa-app@latest my-store
cd my-store
npm run dev
# Runs on localhost:9000
```

```bash
# Create admin user
npx medusa user -e admin@test.com -p password123

# Get token
curl -X POST http://localhost:9000/admin/auth/token \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@test.com", "password": "password123"}'
```

### 2. Configure environment

```bash
cd backend
cp .env.example .env
# Fill in: MEDUSA_API_TOKEN, OPENAI_API_KEY
```

### 3. Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 4. Start backend

```bash
cd support-agent
python -m backend.main
# API runs on localhost:8000
```

### 5. Start frontend

```bash
cd frontend
npm install
npm run dev
# UI runs on localhost:5173
```

---

## Evaluation

### Run metrics against test dataset

```bash
cd support-agent
python evaluation/run_evals.py
```

### Tune thresholds

Edit `config/thresholds.py` after running evaluation.
Each value has a comment explaining how to tune it empirically.

### View live dashboard

Click **📊 Metrics** in the chat UI header.
Or hit: `GET http://localhost:8000/dashboard`

---

## Key Engineering Decisions

| Decision | Justification |
|---|---|
| Regex before LLM for entities | Deterministic, zero cost, 100% accurate for valid formats |
| Combined intent + entity detection | Single LLM call instead of 2; they share context |
| Cosine similarity in ChromaDB | Text embeddings carry meaning in direction not magnitude |
| K determined by evaluation | Hit rate plateaus at K=3 for this domain — measured not assumed |
| Deterministic execution plans | Testable; LLM planning hallucinates steps |
| Async evaluation logging | Never blocks user response; keeps latency under 3s |
| Medusa v1 over v2 | Stable API contracts; v2 still maturing |

---

## Metrics Collected Per Turn

- Intent accuracy
- Entity exact match rate
- RAG hit rate and MRR
- Tool selection accuracy
- Plan completion rate
- Task completion rate
- Avg turns to resolution
- Escalation precision and recall
- Response latency (p50 and p95)
- LLM calls per turn
- Estimated cost per conversation
