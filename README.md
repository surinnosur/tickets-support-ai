# Support Ticket Similarity Assistant

When a new ticket comes in, show similar resolved tickets and how they were fixed. The resolution assistant retrieves a short list, then can ask a language model to rewrite the query and judge relevance. The language model can be turned off, and if it cannot be called, the retrieved neighbors are still shown.

Design: `SOLUTION_DESIGN.md`. Earlier retrieval notes: `design_v1.md`. Scenarios: `TEST_SCENARIOS.md`.

## Assumptions

- Similar means the same problem in the subject, description, and tags. Resolution notes are displayed and are not searched. Category is only a filter.
- Only resolved tickets are eligible. The corpus is one global collection. The seed has no customer or tenant id.
- There are no relevance labels, so the embedding model and the cross-encoder are off the shelf and nothing is fine-tuned.
- A confident wrong neighbor is worse than no neighbor. A product that never appears in history, such as Snowflake in the examples, must not be offered as a fix.
- The agent decides. The draft reply is something to edit, not something the tool sends.
- The language model is an OpenAI-compatible chat completions endpoint. Copy `.env.example` to `.env` and set `LLM_COMPLETIONS_URL` (the client calls `{url}/chat/completions`) and `LLM_SUBSCRIPTION_KEY`. `LLM_MODEL` defaults to `gpt-4o-mini`. The key stays in the API process and is not sent to the browser. The call may fail in this environment. Search still returns the retrieved list and says the model was unavailable.
- Confidence cuts were chosen on this 40-ticket seed. They are not probabilities.
- `POST /reload` is a local demo endpoint. It has no authentication.

## What you need

- Docker, for MySQL 8.4
- Python 3.11
- Node 20+ and pnpm, for the UI

The frontend runs on the host. MySQL runs in Docker. The API can run on the host or in Docker.

## Run

From the repository root:

```bash
docker-compose up -d mysql
```

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/load_and_clean.py
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Copy the example env file and fill in the subscription key there. Do not commit `.env`.

```bash
cp .env.example .env
```

If the table is empty, the API loads the seed itself on startup.

In another shell:

```bash
cd frontend
pnpm install
pnpm dev
```

Open http://127.0.0.1:5173. The dev server proxies `/api` to port 8000.

If `node` is only installed through nvm:

```bash
export NVM_DIR="$HOME/.nvm"
. "$NVM_DIR/nvm.sh"
```

## Tests

```bash
cd backend
.venv/bin/python -m pytest
```

`tests/test_mysql_roundtrip.py` talks to the Docker database. It skips when MySQL is down. The language-model tests use a stub client and do not call the network.

`python scripts/load_and_clean.py --demo-dirty` prints the cleaner on a messy frame and does not write the database.

## API

| Call | Purpose |
| --- | --- |
| `GET /health` | Database up, ticket count |
| `GET /approaches` | The resolution assistant |
| `GET /scenarios` | Queries the UI uses |
| `GET /stats` | Corpus size, vocabulary, last cleaning report |
| `POST /search` | `{subject, description, approach, top_n, min_score, category}` |
| `POST /reload` | Re-read the seed JSON, replace MySQL, refit. Local demo only. No auth. |

The UI uses `llm` with the language model on and `cross_encoder` with it off. Omit `min_score` to use the assistant cut of 0.70 on the model relevance score (0.90 high, 0.75 medium). Retrieval builds the candidate list with BM25 and MiniLM embeddings in a local Chroma directory (`backend/data/chroma`, override with `CHROMA_PATH`), drops duplicates, and reranks with a cross-encoder. The model then sees the top five. Low relevance is dropped. If none remain, the status is `insufficient_match`; the UI may show a high-scoring retrieved ticket for review, clearly marked as not confirmed by the model. A high retrieval score does not establish that its resolution applies. A missing key, a bad URL, a rate limit, a timeout, or a reply that fails validation falls back to that retrieved order. MySQL remains the ticket store. The API rewrites the Chroma directory from MySQL on startup and on `/reload`.

## Dockerized API

`docker-compose up --build` starts MySQL and the API image. Use that when you do not want a virtualenv. Point the UI at port 8000 the same way. Day to day, leave the API on the host so code changes do not rebuild the image. The Vite app is not containerized.

## Not in this build

- A guaranteed live language-model endpoint. The client is wired. The key and URL are not.
- Auth, multi-tenant filters, PII redaction, and incremental indexing
- Fine-tuning (no relevance labels, and 40 tickets is not a training set)
- Stemming
- A production static host for the UI

## Layout

- `data/` — seed tickets and the example incoming tickets
- `v1/ticket_utils.py` — TF-IDF fit, cosine, and `find_top_matches`. Keyword overlap stays as a diagnostic.
- `backend/app/` — cleaning, MySQL, retrieval, the LangChain judge, API
- `frontend/` — React UI
- `docker-compose.yml` — MySQL, optional API
