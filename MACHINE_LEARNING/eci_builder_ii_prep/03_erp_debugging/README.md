# North Ridge ERP — maintenance handoff
**Independent Builder II debugging practice | 90 minutes**

The purchasing and customer-order API was recently migrated from a legacy system. Several business processes are behaving incorrectly. Your task is to identify, reproduce and correct as many distinct defects as possible. The included tests are intentionally incomplete and some fail at baseline. No solution, defect inventory or corrected commit is included.

## Start
Python 3.10+; run from this folder. On Windows use `.venv\Scripts\activate`; on Linux/macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# activate the environment
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn erp.api:app --reload
```

Open http://127.0.0.1:8000/docs for the API. The service creates a local SQLite database on first start; delete `erp.db` while stopped to reset. Tests each use an isolated temporary database. No credentials or remote services are required. The demo `X-Actor` header is a synthetic user ID, not production authentication. A Git repository with a single baseline commit is included in the ZIP; do not search history for fixes.

## Your assignment
Read `BUSINESS_RULES.md`, examine `erp/`, run the existing tests, and reproduce failures. Fix confirmed defects incrementally; add regression tests; preserve public interfaces where feasible. Keep a brief defect ledger (problem, evidence, fix, verification). Do not weaken assertions or change the business rules to make failures disappear. Prioritize business correctness and data integrity over cosmetic refactoring.

Suggested time: 0–10 min reconnaissance; 10–20 min triage; 20–70 min repair and targeted tests; 70–85 min regression; 85–90 min demo. A successful candidate need not fix every defect. Practice scoring: correct independently verified fixes 55%, regression coverage 20%, prioritization and evidence 15%, maintainability and communication 10%. No official ECI rubric is implied.
