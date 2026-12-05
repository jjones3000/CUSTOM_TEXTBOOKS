# Builder II practice — VP technical conversation
**30 minutes | Independent simulation, not an official ECI questionnaire**

## Instructions for interviewer
Ask one primary question at a time. Allow the candidate to answer before choosing a follow-up. Challenge vague claims and ask for concrete decisions, measurements, failure modes and tradeoffs. Do not provide suggested answers. Keep to 30 minutes; select follow-ups according to the response. This guide is not an official scoring rubric.

| Time | Topic |
|---|---|
| 0–4 min | Real-world experience |
| 4–10 min | AI-native development and debugging |
| 10–16 min | Legacy modernization |
| 16–23 min | Agent architecture and reliability |
| 23–28 min | Model selection, evaluation and operations |
| 28–30 min | Candidate questions |

### 1 — Experience (4 min)
Describe a production AI application you personally designed and implemented. What business outcome did it address? What did you own?
Follow-ups: What baseline did you compare against? What did not work? Which components were deterministic? What would you redesign today?

### 2 — Engineering acceleration (6 min)
You have an unfamiliar ERP repository, a Markdown specification and an AI-enabled IDE. Describe how you would deliver and verify a change within one hour.
Follow-ups: How would you divide work between agents without conflicting edits? What evidence would you demand before accepting a fix? How would you handle a passing test suite that contradicts the business specification? What information must not be sent to an external model?

### 3 — Legacy modernization (6 min)
A 20-year-old ERP purchasing module has undocumented calculations and downstream accounting dependencies. How would you replace it without disrupting customers?
Follow-ups: How do you discover rules? How do you distinguish intended behavior from a legacy bug? What is your parity test strategy? How do you handle migration, rollback, transactions and idempotency?

### 4 — Agentic systems (7 min)
Design an assistant that reads purchase orders and inventory, proposes replenishment, and can submit an approved purchase order. Explain the boundaries between the model and the rest of the system.
Follow-ups: How are tool calls authorized? What happens after a timeout where a write might already have succeeded? How do you handle prompt injection in supplier documents? How are human approvals bound to the actual action? When would you use an orchestrated workflow rather than a general agent? How do you trace a failed run?

### 5 — Model selection and evaluation (5 min)
You need to choose between a small inexpensive model, a frontier model and a non-LLM rules engine. How would you decide?
Follow-ups: What data and metrics would you use? How do you avoid leakage and evaluate rare but costly errors? How do you compare latency, cost and task success? How do you detect a regression when prompts, retrieval or models change? When would you use RAG or fine-tuning?

### 6 — Candidate questions (2 min)
Ask the candidate what they would want to learn about the modernization team, its platform, quality standards and how engineering productivity is measured.

## Practice scorecard (interviewer only; no answer key)
Score each dimension 1–5: 1 = unsupported or unsafe reasoning; 3 = workable reasoning with some gaps; 5 = concrete, defensible decisions supported by examples and evidence.

| Dimension | Weight | Score | Evidence / follow-up |
|---|---:|---:|---|
| AI-assisted software engineering | 25% | | |
| Legacy modernization judgment | 20% | | |
| Agent design and safety | 20% | | |
| Evaluation and model selection | 20% | | |
| Communication and ownership | 15% | | |

After the interview, identify three strengths, three improvement areas and one concrete practice task. Avoid scoring based on terminology alone.
