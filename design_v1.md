# Design v1 — Support Ticket Similarity Assistant

The current write-up is `SOLUTION_DESIGN.md`. The product UI is the resolution assistant only. The notes below are the earlier comparison of the retrieval pieces that assistant still uses inside the shortlist.

## Problem

Agents handle about 150 new tickets a day. A new ticket often matches a problem the team already solved, but the agent does not see that history, so they either re-investigate or give a different answer than the one given last month. The assistant should, for a new ticket, show similar resolved tickets and how those were resolved.

Volume will grow as new customers arrive. The ask does not require a model. It requires a trustworthy neighbor list.

## What v1 does

An agent (or, in this build, a tester) pastes a subject and description. The service ranks the resolved history with TF-IDF cosine similarity and returns the past ticket, the terms that drove the score, and the resolution notes. If the best score is under a confidence cut, the UI says there is no strong match and tells the agent not to copy a resolution.

BM25 is a second ranker in its own module. Hybrid sparse+dense search is a third ranker: BM25 fused with sentence-transformers, vectors persisted by the Chroma Python package.

## Assumptions

- **Similar means "same kind of problem," not "same category" and not "same fix."** The new ticket has no resolution yet. The index is built from subject (counted twice), description, and tags. Resolution notes are stored and shown, and they are excluded from the vector. Matching on the fix would retrieve tickets that share solution jargon rather than symptoms.
- **Only resolved tickets are safe to imitate.** The seed data is entirely `resolved`. Search skips any other status. An empty resolution is allowed in the cleaner, and the UI says so instead of inventing one.
- **The agent stays in the loop.** Nothing is auto-replied. A high score is still a suggestion. NT-1 is the example: it ranks the password-reset ticket first, but that past fix was "the email arrived and the temporary password was shown in all caps," while the new ticket is "the email never arrived." Adjacent, not identical.
- **There are no relevance labels.** Nobody has marked which past tickets were actually useful. Category is a coarse bucket (about five tickets each), not a similarity judgment.
- **English, short tickets, one global corpus.** The seed has no customer id, product tier, or queue. v1 searches all history. A per-customer or per-product filter is a later parameter, not a default, because the value of the tool is reused fixes across customers.
- **Growth is large for a person and small for this algorithm.** 150 tickets a day is on the order of 50k tickets a year if most of them are resolved into the corpus. An in-memory TF-IDF matrix of short documents at that size is still a small process (refit on the order of seconds, not a cluster). "A lot more volume" is treated as about 10x, not 1000x.
- **Latency budget is interactive.** The agent is waiting on the ticket screen. Target is well under a second. This corpus answers in milliseconds.
- **A wrong confident neighbor is worse than no neighbor.** Novel issues (the Snowflake example) must come back as low confidence. A HubSpot re-auth playbook shown as "the answer" is the failure the team described.
- **The confidence cut 0.28 is a property of this 40-ticket collection,** chosen by reading scores on the seed and the four example tickets. It is not a probability. It has to be re-tuned when the corpus grows, because IDF changes when terms become common.
- **The demo is local and unauthenticated.** `POST /reload` will replace the table from the seed file. That is acceptable for a case-study box and not acceptable on a shared network.

## Why fine-tuning is not available for this problem

Fine-tuning is not a switch we can flip on 40 tickets. The missing piece is a training signal that matches the decision, and the corpus is too small to update a model without memorizing it.

1. **A retriever fine-tune needs pairs or triples.** Contrastive training wants (new ticket, relevant past ticket, irrelevant past ticket), or at least graded clicks. We do not have agent judgments, "used this resolution" events, or a held-out labeled set. Fitting weights and then demoing the same four examples would be circular.

2. **Category is the wrong label.** Eight categories with about five tickets each teach "same queue," not "same fix." A login ticket and an SSO blank-page ticket share a category and need different resolutions. The Snowflake ticket has no category to learn: that integration never appears. The cases that matter most are the ones with no positive examples.

3. **Supervised fine-tuning of a language model answers a different question.** SFT wants (prompt, ideal response). The product is a ranked list plus the historical resolution, which we already store verbatim. We do not have gold agent replies beyond those notes. Training a model to emit a resolution from 40 notes would memorize phrasing ("idempotency keys", "Okta attribute mapping") and would still not know when to say "I have not seen this."

4. **Forty short documents cannot move a pretrained model usefully.** Embedding fine-tuning and LLM fine-tuning need orders of magnitude more in-domain text, plus a validation split large enough to choose a checkpoint. A split of this file is about eight tickets. Gradient steps will overfit the wording we have and make the model more confident on the out-of-distribution ticket, which is the opposite of what we want for Snowflake.

5. **The errors we care about are not in the training support.** Typos, negation, and paraphrase ("empty screen" vs "blank page") are not fixed by gradient updates on a corpus that does not contain those paraphrases. An off-the-shelf embedding model transfers to paraphrases better than a model fine-tuned on 40 tickets. That is the hybrid option, and it is deliberately not called fine-tuning.

6. **Inspectability matters for this user.** Support leads will ask why two tickets were linked. TF-IDF can show the terms. A fine-tuned dense model cannot, unless we add a separate explanation step we also cannot train.

What would change this later: agents mark "used this" / "not relevant" for a few thousand tickets, those judgments are frozen into an eval set, and only then is a small bi-encoder fine-tuned. Until that log exists, fine-tuning is not a technique we can apply honestly.

## Load and clean (pandas)

The seed file is already tidy. The pipeline still runs so a messier export fails in a known way. `pandas.read_json` is the wrong call: the file is `{"tickets": [ ... ]}`, and `read_json` would make one row whose cell is the list. The loader reads the JSON, takes the list, and builds the frame with `DataFrame.from_records`.

Steps in `backend/app/cleaning.py`, executed by `backend/scripts/load_and_clean.py`:

1. **Load.** 40 rows, columns `ticket_id`, `category`, `subject`, `description`, `resolution_notes`, `tags`, `created_at`, `status`.
2. **Normalize text.** String columns are filled, non-breaking spaces removed, internal whitespace collapsed, ends stripped.
3. **Parse `created_at` with `errors="coerce"`.** A non-empty value that does not parse counts as unparseable and becomes a null date. The row is kept if it still has an id, subject, and description.
4. **Drop rows missing `ticket_id`, `subject`, or `description`.** They cannot be stored or retrieved.
5. **Deduplicate `ticket_id`.** Sort by parsed date (unknown dates first) and original order, keep the last row. The latest dated copy wins.
6. **Normalize tags** on the surviving rows. A list is kept. A comma-separated string is split. Tokens are lowercased, restricted to letters, digits, and hyphens, and de-duplicated.
7. **Build `search_text`.** Subject, subject again, description, then tags with hyphens turned into spaces. Resolution notes are not included.
8. **Replace the MySQL `tickets` table** inside one transaction. The TF-IDF matrix is fit from `search_text` after the read-back. MySQL is the record; the matrix is derived.

On the seed file the report was: 40 in, 0 dropped for missing fields, 0 duplicate ids, 0 bad dates, 0 tag strings, 0 empty resolutions, 40 written to MySQL.

The unit test `test_dirty_rows_are_collapsed_deduped_and_typed` runs the same function on a frame with a padded id, a duplicate id, a blank subject, a bad date, an empty resolution, and a tag string. `python scripts/load_and_clean.py --demo-dirty` prints that path and does not touch the database.

## Architecture

```mermaid
flowchart LR
  ui["React UI<br/>Vite on the host"] -->|"/api proxy"| api["FastAPI"]
  api --> idx["TF-IDF matrix<br/>in memory"]
  api --> db[("MySQL 8.4<br/>Docker")]
  json["data/tickets.json"] -->|"pandas clean"| db
  db -->|"read rows, fit"| idx
  utils["v1/ticket_utils.py"] -->|"TF-IDF fit and cosine"| api
```

- **MySQL** holds the cleaned tickets (`ticket_id` primary key, tags as JSON, `search_text` as stored). Docker image `mysql:8.4`, database `support_tickets`, user `tickets`.
- **FastAPI** (`backend/app/main.py`) fits the index at startup. If the table is empty it loads the seed. `POST /search`, `GET /approaches`, `GET /scenarios`, `GET /stats`, `POST /reload`.
- **The index** is a scikit-learn `TfidfVectorizer`: unigrams and bigrams, sublinear term frequency, English stop words plus "customer" / "customers", apostrophes removed so `customer's` does not become the token `customer` plus a stray `s`. Before that, SymSpell rewrites a token that is neither English nor already in the history when a history word is within one edit (3–4 letters) or two edits (5 or more). Suggestions are history words only. No stemmer. Ranking is cosine similarity.
- **`v1/ticket_utils.py` is the TF-IDF ranker.** `fit_tfidf` builds the unigram and bigram matrix. The API passes spell correction in as the vectorizer preprocessor. `find_top_matches` ranks a new string against ticket dicts with the same formula. `keyword_overlap_score` is still the old diagnostic: `|query ∩ doc| / |query|`, stop words kept, so the query "the" scores 1.0. That number is returned on each hit as `keyword_overlap`. A test locks it so ranking does not drift back to overlap.
- **React + TypeScript + Vite + pnpm** is the test bench: approach picker, the example tickets, the known weak queries, subject and description, top-N, and the confidence cut. Scenarios are served by the API so the UI and the tests share one list.

## Approaches

| Approach | v1 | Why it is or isn't here |
| --- | --- | --- |
| TF-IDF cosine | Built | No labels required. Rare terms beat boilerplate. Matched terms are visible. Fast on this corpus and on a year of tickets. |
| BM25 | Built, separate module | Okapi BM25 in `bm25_search.py`. Same tickets and spell correction, subject indexed once, its own confidence cut (19 on this seed). Scores are not cosine. On these short tickets it agrees with TF-IDF on the example queries. The Snowflake neighbor still scores close to a real match, so the cut is tight and seed-specific. |
| Hybrid sparse + dense | Built | BM25 fused with all-MiniLM-L6-v2 cosine. Vectors are written by the Chroma Python client to `backend/data/chroma`. Order is reciprocal rank fusion. The printed score is the cosine. Not fine-tuned. |

## Test scenarios

Happy path, locked by `backend/tests/test_search_scenarios.py`. Scores below are from the seeded index and will move a little if the vectorizer changes; the tests lock the ticket id and the confidence flag, not the third decimal.

| Scenario | What should happen |
| --- | --- |
| Password reset email never arrives (NT-1) | T-1001 first, score about 0.63, confident. Read the resolution before reusing it. |
| Revenue chart is blank (NT-2) | T-1201 first, about 0.47, confident. |
| Charged twice (NT-3) | T-1303 first, about 0.51, confident. |
| Snowflake integration (NT-4) | Not confident. Top neighbor is T-1105 (HubSpot auth error, about 0.25) because of "integration", "failing", and "error". That resolution is the wrong playbook. |

Where TF-IDF does not work well:

| Scenario | What goes wrong |
| --- | --- |
| Paraphrase of the Okta blank page, with none of SSO / Okta / login / blank | A person reads this as T-1002. Sparse search shares almost nothing with that ticket. Hybrid can surface it when the embedding cosine is high enough. The confidence cut still refuses a nearest neighbor that is only loosely related. |
| Typos within edit distance (`logn`, `paswrd`, `emial`, `lnk`) | Corrected onto history words before TF-IDF. T-1001 comes back confident. `cheked` stays, because `checked` is not in the history. |
| Garbling past the limit (`pswrd`, `eml`, `lgn`) | Not rewritten, and not snapped to a nearby English word such as `sword`. No confident password match. |
| "Not a billing problem" plus a blank revenue chart | English stop words drop "not". Billing tokens stay. T-1201 still wins (about 0.40), and the seat-count invoice ticket sits second (about 0.25). Negation is not understood. |
| "Seeing duplicate items" | T-1103 (dedupe records after re-sync, about 0.24) and T-1303 (refund a double charge, about 0.11) both match the word "duplicate". The fixes contradict. The score stays under the cut. Copying either resolution blindly is the original incident. |
| "Seeing duplicates" (plural) | No stemmer. The sync ticket is tagged `duplicates`. The billing ticket is tagged `duplicate-charge`. The plural query hits one tag and misses the charge entirely, at a weak score. |
| "Dashboard is broken" plus boilerplate | "Dashboard" is in many categories, so IDF pushes the best score to about 0.15, under the cut. The starter overlap scorer looks stronger because a handful of shared words cover a short query. |
| Query that only exists in a resolution ("idempotency keys") | Those words are not in the index. T-1303 ranks only on "charge", under the cut. Indexing fixes would reward "sounds like the solution." |
| Query is the single word "login" | Several auth tickets sit in a tight band around 0.21–0.25. The starter scorer reports 1.0. The order inside the band is not a diagnosis. |

Also covered by tests: a category filter keeps only that category and the unfiltered query still surfaces other categories; an empty corpus returns no matches; BM25 is checked separately in `tests/test_bm25.py` and agrees on these scenarios; hybrid is checked in `tests/test_hybrid.py`, including a MiniLM run that returns five hits.

## Tradeoffs

- **Lexical v1 vs embedding v1.** Embeddings would catch the paraphrase case and would be worse at explaining a hit, heavier to run, and no better on Snowflake until similar tickets exist. Keyword search is the right v1. Hybrid is the planned v2, still without fine-tuning.
- **TF-IDF vs BM25.** Both are built, in `tfidf_search.py` and `bm25_search.py`, so the UI can switch without mixing their scores. TF-IDF repeats the subject and explains a hit from the product of the two vectors. BM25 indexes the subject once and normalizes document length. On this seed they pick the same top ticket for the worked examples. BM25 does not pull the Snowflake ticket far enough below a real match, so its cut is tight. Neither score is a probability, and the two cuts are not interchangeable.
- **Stop word list includes "not".** This stops boilerplate from dominating and makes negation invisible. Kept, and called out as a known hole, rather than building a negation parser for v1.
- **No stemmer.** Stemming would join duplicate/duplicates and would also collapse unrelated words. With 40 tickets the collisions are easier to see than the misses, so stemming stays off.
- **Subject counted twice.** Title terms outweigh a long description without a second model. A pasted email that repeats itself can still dilute the query. Accepted.
- **Threshold plus a list, not a hard filter.** Low neighbors are still shown, with a banner. Hiding them makes the Snowflake case look like an empty product. Showing them without the banner invites copying the wrong fix.
- **MySQL rather than a JSON file or SQLite.** Forty rows do not need a server. The record has to outlive the process once agents resolve 150 tickets a day, and more than one API process has to read it. The index is not stored in MySQL; it is rebuilt from the table. SQLite would have been less machinery for a single-user demo. MySQL is the system of record we would actually hand an on-call, and it runs from Docker so nobody installs a server by hand.
- **Full table replace on reload.** Simple and correct at this size. Wasteful once the table is large. Incremental upsert is future work. One new resolved ticket should refit or patch the matrix; v1 refits the whole matrix, which is cheap here.
- **Global corpus.** Without a tenant id in the data, filtering would be fiction. When ids exist, the filter belongs in the query, with a fallback to global history so a small customer still sees known fixes.
- **Keyword overlap stays a diagnostic inside v1.** `keyword_overlap_score` still divides by the query size and keeps stop words. Ranking with that function would recreate the "every short query looks certain" failure. TF-IDF is the method `find_top_matches` now calls.

## Docker, and why the UI stays on the host

MySQL runs in Docker. That is the part that is painful to install by hand and the part whose version and charset have to be pinned (`utf8mb4`).

There is a real advantage to containerizing the API as well, and `backend/Dockerfile` plus the `api` service in `docker-compose.yml` do that:

- The reviewer gets the same CPython, numpy, and scikit-learn without a virtualenv.
- The API and MySQL share a compose network. The host does not need a database on 3306 for that mode.
- A later deploy target is the same image.

The day-to-day path in the README is still MySQL in Docker and uvicorn on the host. Rebuilds of the image are slow compared with editing a Python file, and tracebacks are easier outside the container.

Containerizing the Vite UI during development does not buy those things:

- The UI holds no data and no native libraries. `pnpm install` is the reproducible step, and the lockfile already does that.
- The browser is on the host either way.
- Hot reload against a mounted source tree means polling and extra file-watching pain, for a process we restart constantly while tuning the test bench.
- A production frontend *should* be a built static tree behind a web server, possibly in a container. That is a deploy concern. It does not make the dev loop better, so v1 does not do it.

## What I would do with more time, data, or budget

- Log "used this resolution" / "not this one" and build a frozen eval set before touching any model.
- Add hybrid fusion of this BM25 ranker with a small off-the-shelf embedding model. Compare it with both sparse rankers on a frozen set. Do not fine-tune until the log is large enough.
- Widen spell correction only with care. Today a suggestion has to be a word the history already uses, and the edit limit is short, so boilerplate and new product names stay put. A character n-gram index would catch the farther garblings without a dictionary.
- Per-tenant filter once the export has an account id.
- Auth on `/reload`, and an upsert path instead of a full replace.
- Revisit the 0.28 cut with a score-gap rule once scores compress.

## Known limitations

- The confidence cut is hand-set on this seed.
- No stemming, no negation handling, no paraphrase match. Spell correction only covers a short edit distance onto words the history already contains.
- Hybrid, BM25, and TF-IDF each have a hand-set cut for this seed. The Chroma directory is rebuilt from MySQL on startup.
- `/reload` is open.
- Synthetic English tickets only. The cleaner has not been run on a real export with HTML, quoted replies, or attachments.
- The UI was exercised through the Vite proxy and a production build. A human still needs to click through it in a browser; this environment has no browser automation.
