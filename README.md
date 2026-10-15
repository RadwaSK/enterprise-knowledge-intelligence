# Enterprise Knowledge Intelligence Platform

A permission-aware, evidence-grounded RAG assistant that answers questions from internal documents while enforcing document-level permissions, policy authority, and citation validation — entirely local, on CPU, no GPU or paid API required.

Built with FastAPI, React, PostgreSQL + pgvector, and a local quantized LLM (Qwen3-1.7B via llama.cpp). Developed as a technical assessment for Kentrick.AI.

> The identity selector in the UI simulates authenticated users for demo purposes; it is not a production authentication mechanism.

## Running it

**Requirements:** Docker Desktop (with Compose). ~5 GB disk, ~4 GB free RAM, internet access for the first run only (model/image downloads).

```bash
docker compose up --build
```

First run builds the images, downloads the local models (~2 GB), starts PostgreSQL, and ingests the supplied documents. Subsequent runs are fast — nothing is re-downloaded.

Open **http://localhost:5173**, pick one of the three demo identities, and ask a question. CPU inference takes roughly 40–120 seconds per answer.

Sample questions to try per identity are in [`TestCases.md`](TestCases.md).

To stop: `docker compose down` (preserves data). `docker compose down -v` deletes everything, including the database.

### Command line

```bash
# Generate a grounded answer
docker compose exec backend python -m app.answering --user u-proc-310 \
  "Who must approve a USD 300,000 vendor contract?"

# Retrieve authorized evidence without generation
docker compose exec backend python -m app.retrieval --user u-eng-104 \
  "How much notice do I need for annual leave?"
```

### Tests and evaluation

```bash
docker compose exec backend python -m pytest
docker compose exec backend python -m app.evaluation.run
docker compose exec backend python -m app.evaluation.answers
docker compose exec frontend npm test
```

- **`pytest`** — backend unit/integration tests (authorization, ingestion, retrieval, validation, API). Fast, no real model required.
- **`app.evaluation.run`** — retrieval/authorization evaluation. Builds a disposable scratch copy of the database, embeds it with the real local embedding model, and checks every case in `evaluation/cases.jsonl`: was the right evidence retrieved, was access enforced, was the correct policy version selected. No text generation. The real database and documents are never touched.
- **`app.evaluation.answers`** — the full pipeline, end to end: retrieval → authority selection → real local-model generation → citation/claim validation → answer or abstain. Runs every case in `evaluation/answer_cases.jsonl` against the real model (no mocks), so it's slow (~1 min/question).
- **`npm test`** — frontend component tests (Vitest).

Both evaluation commands exit non-zero on a critical failure (an unauthorized disclosure, an unsupported published answer, a broken citation) and write a JSON report under `evaluation/results/` (git-ignored, regenerated each run).

Full results and methodology: [`evaluation/reports/FINAL_EVALUATION_REPORT.md`](evaluation/reports/FINAL_EVALUATION_REPORT.md).

## Local RAG Architecture

Built with React, FastAPI, PostgreSQL + pgvector (local embeddings), and a local Qwen3 model via llama.cpp — no cloud services in this path.

Each question goes through the same five steps, regardless of user or question:

1. **User question + demo identity** — the backend resolves the selected test user's permitted documents from the supplied identity/entitlement files.
2. **Permission-aware retrieval** — PostgreSQL full-text search and pgvector semantic search both run with the authorization filter already applied, then combine via reciprocal rank fusion. Unauthorized documents are excluded before ranking, not filtered afterward.
3. **Authority and evidence checks** — the backend picks the applicable policy version, flags conflicting or retired sources, and checks whether the authorized evidence is actually sufficient to answer.
4. **Local generation** — the Qwen3 model (CPU, via llama.cpp) drafts an answer using only the permitted, sufficient evidence.
5. **Answer verification** — every claim and citation is checked against the source text. An answer that isn't supported is withheld or marked for review rather than shown as fact.

```text
User question + demo identity
        ↓
SQL authorization filtering
        ↓
BM25/full-text + pgvector → RRF fusion
        ↓
Authority, version and evidence sufficiency checks
        ↓
Local Qwen3 generation → claim/citation validation
        ↓
Verified answer or safe abstention
```

## Azure Production Design

Design-only (no deployed Azure resources) for how this prototype would evolve into the production platform. Two diagrams in [`AzureDesigns/`](AzureDesigns/):

**Runtime / request path** — React on Static Web Apps, Entra ID sign-in, Container Apps running the same FastAPI orchestration/authorization logic as the local prototype, Azure AI Search for ACL-filtered hybrid retrieval, Azure Database for PostgreSQL as the authoritative source of ACLs/document versions (Container Apps rechecks against it before sending evidence to the model), Azure AI Foundry for grounded generation, Key Vault/Managed Identity for secrets, and App Insights/Monitor/Cost Management for observability. Fails closed on stale entitlements or an unavailable dependency.

![Azure App Architecture](AzureDesigns/AzureAppArchitecture.png)

**Content lifecycle / ingestion** — Blob Storage → Event Grid → Service Bus (durable, retry/DLQ) → Container Apps Jobs (validate/extract/hash/chunk/embed) → staged in PostgreSQL and AI Search as an *inactive* version pending owner review, then explicitly promoted or retired through the Container Apps API. Revocations apply immediately at the API/PostgreSQL layer, ahead of the async search index update, so a retired document stops being served before its index entry catches up.

![Ingestion Pipeline](AzureDesigns/IngestionPipeline.png)

## Decision Walkthrough

[https://drive.google.com/file/d/1zjRwQavlSoPZaMpw7flVsMcdPkNUvZRx/view?usp=sharing](Walkthrough Video) — 5–7 minute recording covering the decisions behind the local implementation and the Azure design.

## Known Limitations / Future Work

- **Answer coverage:** the small local model only produces a verified answer for 12 of 35 answerable evaluation questions; the rest are safely withheld rather than answered wrongly.
- **Claim validation is mechanical:** quotes, numbers and listed conditions are checked, not full semantic entailment — a real quote can still be incomplete.
- **Speed:** ~40–120 s per model-backed answer, one request at a time, ~3 GB RAM for the backend.
- **Human review:** backend states (`review_required`, etc.) exist; there is no reviewer queue or UI.
- **Evaluation dataset:** 49 cases, written by the same team that built the system — not a general accuracy benchmark.
- **Authentication:** the identity selector is a demo affordance, not real auth.
- **Not implemented (local prototype only):** production identity integration, semantic entailment/contradiction checking, scalable multi-request inference, and automated document ingestion pipelines. These are addressed by the Azure design above, not built locally.

## Disclaimer

This is a mock implementation built for a technical assessment. Radwa Khattab is the project owner, responsible for its design, implementation, and final submitted version. AI-assisted was used in implementation, revised by Radwa.
