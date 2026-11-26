# v1 — TF-IDF ticket similarity

This folder is the first retrieval approach. The seed tickets live one level up, in `data/`, so later approaches can share the same files.

## Contents

- `ticket_utils.py` — load tickets, build the indexed text, fit TF-IDF, and rank. The API calls `fit_tfidf` from here.
- `../data/tickets.json` — about 40 synthetic resolved tickets.
- `../data/new_tickets_example.json` — incoming tickets, including a Snowflake case with no close historical match.

## What the ranker does

`find_top_matches` and `fit_tfidf` score cosine similarity over unigrams and bigrams. The indexed ticket is the subject twice, the description, and the tags. Hyphens in tags become spaces. Resolution notes are not indexed. The confidence cut on this seed is `DEFAULT_MIN_SCORE` (0.28).

`keyword_overlap_score` is still here as a diagnostic. It is `|query words ∩ ticket words| / |query words|` and it keeps stop words, so a one-word query that appears anywhere scores 1.0. Do not rank with it.

Spell correction stays in the API. Pass a `preprocessor` into `fit_tfidf` when you want it. A direct call to `find_top_matches` does not spell-correct.
