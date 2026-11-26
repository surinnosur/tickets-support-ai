"""Queries used by the UI and by pytest.

`group` is `expected` when TF-IDF should surface the right history, and
`fragile` when this representation is likely to mislead an agent.
"""

from __future__ import annotations

SCENARIOS: list[dict] = [
    {
        "id": "nt1-password-email",
        "group": "expected",
        "title": "Password reset email never arrives",
        "subject": "Can't log in, password reset email never arrives",
        "description": (
            "A customer requested a password reset an hour ago and says the "
            "email still hasn't shown up, even after checking spam."
        ),
        "note": (
            "Should rank T-1001 (password reset token shown in the wrong case) "
            "first. The fix is adjacent, not identical: T-1001 is 'email arrived "
            "but the password looks wrong', this ticket is 'email never arrived'. "
            "The agent still needs to read the resolution before reusing it."
        ),
    },
    {
        "id": "nt2-blank-revenue-chart",
        "group": "expected",
        "title": "Revenue chart is blank",
        "subject": "Chart shows nothing for the revenue tab",
        "description": (
            "The revenue tab on the main dashboard is completely empty for this "
            "customer, no bars, no error message, just white space."
        ),
        "note": "Should rank T-1201 (revenue chart renders as an empty white box) first.",
    },
    {
        "id": "nt3-double-charge",
        "group": "expected",
        "title": "Charged twice",
        "subject": "Getting charged twice this month",
        "description": (
            "Customer's card statement shows two charges for what should be a "
            "single monthly subscription payment."
        ),
        "note": "Should rank T-1303 (duplicate charge for one billing cycle) first.",
    },
    {
        "id": "nt4-snowflake",
        "group": "fragile",
        "title": "Snowflake integration, no history",
        "subject": "Our data warehouse integration with Snowflake is failing",
        "description": (
            "Customer set up a new integration to sync data into their Snowflake "
            "warehouse and it's failing with an unclear connection error. This is "
            "a newer integration type we haven't seen many tickets about yet."
        ),
        "note": (
            "No historical ticket mentions Snowflake. Shared words (integration, "
            "sync, failing, error) will still pull up HubSpot, Salesforce, or a "
            "stuck sync. Those resolutions (re-auth, dedupe) are the wrong fix. "
            "The result must be a low-confidence 'no strong match', not a confident "
            "suggestion."
        ),
    },
    {
        "id": "paraphrase-sso",
        "group": "fragile",
        "title": "Paraphrase with no shared product terms",
        "subject": "Identity provider returns them to an empty screen",
        "description": (
            "After they authenticate at their identity provider, our app comes "
            "back as an empty screen. No error is shown. They use the same "
            "company portal as the rest of the employees."
        ),
        "note": (
            "A person reads this as T-1002 (Okta SSO redirects to a blank page). "
            "The query never says SSO, SAML, Okta, login, or blank. 'Empty screen' "
            "does not share tokens with 'blank page'. TF-IDF cannot cross that gap. "
            "Off-the-shelf embeddings are the tool that would, which is why hybrid "
            "search is on the roadmap and not faked here."
        ),
    },
    {
        "id": "typos",
        "group": "expected",
        "title": "Typos within edit distance",
        "subject": "Cant logn, paswrd reseet emial never arives",
        "description": "User cheked spam and the lnk still isnt there.",
        "note": (
            "SymSpell rewrites a token only when it is not already a word and a "
            "history word is close: logn to login, paswrd to password, emial to "
            "email, reseet to reset, lnk to link. T-1001 should lead. cheked and "
            "isnt are left alone (checked is not in the history, isnt is a real "
            "contraction). The suggestion is still the adjacent password-reset fix, "
            "not proof the email was sent."
        ),
    },
    {
        "id": "negation",
        "group": "fragile",
        "title": "Negation does not remove tokens",
        "subject": "Not a billing or invoice problem",
        "description": (
            "This is not about seats, invoices, or a credit card. The revenue "
            "chart is a blank white box with no bars and no error."
        ),
        "note": (
            "English stop-words drop 'not'. The billing words stay in the vector "
            "and compete with the chart words. A billing ticket can outrank or "
            "sit beside the right chart ticket. Do not treat rank 1 as a denial "
            "of the other topics named in the text."
        ),
    },
    {
        "id": "ambiguous-duplicate",
        "group": "fragile",
        "title": "Ambiguous word: duplicate",
        "subject": "Seeing duplicate items",
        "description": "Customer says there are duplicate items and wants them removed.",
        "note": (
            "T-1103 (duplicate records after re-sync) and T-1303 (charged twice, "
            "tag duplicate-charge) are different fixes: a dedupe script versus a "
            "refund. A one-line query does not say which. The UI must show both "
            "neighbors and the agent has to choose. Copying either resolution "
            "blindly is the failure mode the support team described."
        ),
    },
    {
        "id": "boilerplate",
        "group": "fragile",
        "title": "Boilerplate with no specific symptom",
        "subject": "Dashboard is broken",
        "description": "Customer reports an issue with the dashboard and wants it fixed as soon as possible.",
        "note": (
            "'Dashboard' appears in many categories (render, permissions, "
            "performance, export). IDF downweights it, and little else is left, "
            "so the top score should stay under the confidence line. The starter "
            "keyword-overlap scorer does the opposite: it can look strong because "
            "a few shared words cover most of a short query."
        ),
    },
    {
        "id": "resolution-jargon",
        "group": "fragile",
        "title": "Query that only matches a past fix, not a symptom",
        "subject": "Question about idempotency keys",
        "description": "Do payment retries use idempotency keys so a retry cannot double charge?",
        "note": (
            "That phrase lives in T-1303's resolution notes, not in its subject "
            "or description. The index deliberately ignores resolution notes, so "
            "this query must not come back as a confident symptom match. Indexing "
            "fixes would reward 'sounds like the solution' over 'sounds like the "
            "problem', and the new ticket does not have a solution yet."
        ),
    },
    {
        "id": "short-query",
        "group": "fragile",
        "title": "Single common word",
        "subject": "login",
        "description": "",
        "note": (
            "Several auth tickets share 'login' and their scores sit in a tight "
            "band. The starter overlap scorer reports 1.0 because the only query "
            "word appears in the ticket. TF-IDF is less extreme, and the confidence "
            "cut still rejects it, but the order inside the band is not a diagnosis. "
            "A one-word query needs a follow-up, not a copied resolution."
        ),
    },
    {
        "id": "typo-too-far",
        "group": "fragile",
        "title": "Typo beyond the edit limit",
        "subject": "pswrd eml lgn broken",
        "description": "rst never showed up for this user.",
        "note": (
            "These garblings are more than the allowed edit distance (one edit "
            "for a 3-4 letter token, two for a longer one), so they are not "
            "rewritten. pswrd does not become password, and it must not be "
            "pulled toward an unrelated English word like sword. The password "
            "ticket should not come back as a confident match."
        ),
    },
    {
        "id": "plural-duplicate",
        "group": "fragile",
        "title": "Plural does not match the singular",
        "subject": "Seeing duplicates",
        "description": "Customer says they are seeing duplicates and wants them removed.",
        "note": (
            "There is no stemmer. The sync ticket is tagged 'duplicates' (plural) "
            "and the double-charge ticket is tagged 'duplicate-charge' (singular). "
            "This query hits the tag that happens to be plural and misses the "
            "billing ticket entirely. The score stays weak. An agent who only "
            "glances at rank 1 can still walk away with the wrong playbook "
            "(dedupe records instead of refund a charge) if they ignore the "
            "low-confidence banner."
        ),
    },
]
