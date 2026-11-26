# Test scenarios

The same queries live in `backend/app/scenarios.py`. The UI loads them from `GET /scenarios`. Pytest locks the behavior in `backend/tests/test_search_scenarios.py`.

Run the tests from `backend/` with the virtualenv active:

```bash
python -m pytest
```

The MySQL round-trip is skipped if Docker is not up. With MySQL running it reloads the 40 seed tickets and checks that the blank-chart query still ranks T-1201.

In the UI, click a chip. The page runs the resolution assistant only. Retrieval still builds a short list, then a language model rewrites the query and drops weak tickets when `LLM_COMPLETIONS_URL` and `LLM_SUBSCRIPTION_KEY` are set. If that call cannot be made, the banner says the model was unavailable and the retrieved neighbors stay visible.

Confidence cut defaults to 0.28. Scores below are approximate.

## Expected to work

| Chip | Top hit | Reading |
| --- | --- | --- |
| Password reset email never arrives | T-1001, about 0.63, confident | Same neighborhood as the password-reset ticket. The past fix was a display bug in the email, not a missing email. Read it before reusing it. |
| Revenue chart is blank | T-1201, about 0.47, confident | Empty revenue chart. Strong lexical overlap (`revenue`, `chart`, `blank`, `bars`). |
| Charged twice | T-1303, about 0.51, confident | Duplicate monthly charge. Resolution was a refund plus idempotency keys. |
| Typos within edit distance | T-1001, about 0.60, confident | `logn`→`login`, `paswrd`→`password`, `emial`→`email`, `reseet`→`reset`, `lnk`→`link`. `cheked` is not rewritten, because `checked` never appears in the history. |

## Known weak spots

| Chip | What you should see | Why TF-IDF fails |
| --- | --- | --- |
| Snowflake integration, no history | Not confident. Top is often T-1105 (HubSpot), about 0.25, on `integration`, `failing`, `error`. | No ticket mentions Snowflake. The nearest words point at a different integration. Copying that resolution would be the wrong playbook. |
| Paraphrase with no shared product terms | Not confident. T-1002 (Okta, blank page) is not first and scores under about 0.15. | "Empty screen" and "identity provider" do not share tokens with "SSO", "Okta", or "blank page". This is the case for off-the-shelf embeddings later. |
| Typo beyond the edit limit | Not confident. No spelling edits. T-1001 should not lead. | `pswrd`, `eml`, `lgn`, and `rst` are farther than the limit (one edit under 5 letters, two edits at 5 or more). They are not snapped to an unrelated English word. |
| Negation | T-1201 still leads, about 0.40. A billing ticket (T-1301, seats / invoice) is second, about 0.25. | The stop list removes `not`. The billing words remain in the vector. |
| Ambiguous word: duplicate | T-1103 then T-1303, both under the cut (about 0.24 and 0.11). | One shared word, two fixes: dedupe synced records, or refund a charge. |
| Plural does not match the singular | T-1103 weakly (tag `duplicates`). T-1303 (`duplicate-charge`) does not appear. | No stemmer. Plural and singular are different terms. |
| Boilerplate | Best score about 0.15, not confident. Keyword overlap from `ticket_utils` is higher than the TF-IDF score. | `dashboard` is common, so IDF downweights it. The starter scorer does not. |
| Resolution jargon only | Not confident. "Idempotency" matches nothing. T-1303 may appear on `charge` alone, under the cut. | Resolution notes are not indexed. |
| Single common word `login` | A tight band of auth tickets around 0.21–0.25, under the cut. Keyword overlap is 1.0. | Several tickets contain the only query word. The order is not a diagnosis. |

## Cleaner checks

`python scripts/load_and_clean.py --demo-dirty` cleans a four-row messy frame and does not write MySQL. It drops a blank subject, keeps the later copy of a duplicate id, counts bad dates, and coerces a tag string.

`python scripts/load_and_clean.py` loads `data/tickets.json`, prints the report (40 rows, nothing dropped), and replaces the MySQL table.
