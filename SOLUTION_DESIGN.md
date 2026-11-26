# Solution design — similar past tickets

## Problem

Support agents often solve a ticket the team already closed, or give a different answer from last month. When a new ticket arrives, show a few similar closed tickets and how they were fixed. If nothing in the history is close enough, say so. The team handles about 150 new tickets a day and expects that to grow. A sure but wrong suggestion is worse than no suggestion. The agent still decides what to send.

## Assumptions

"Similar" means the new problem sounds like a past problem. The search uses the subject, the description, and the tags. The old fix is shown to the agent and is not used to find the match, because the new ticket has no fix yet.

Nobody has marked which past tickets were actually the right ones, so the models are not trained on this history. Category is only a filter. All tickets sit in one shared history. The sample data has no customer id. For about a year of growth, on the order of 50,000 short tickets, keeping the search index in memory and rebuilding it from the database is still enough, and the answer has to feel quick.

If the new ticket names a product that never appears in the history, such as the Snowflake example, it must not be offered as a match. The confidence lines were chosen for this small sample. They are not probabilities, and each search method has its own line.

The language-model step can be turned off. The web address and the subscription key are read from `.env` (see `.env.example`). A value already set in the shell wins over the file. The key is not stored in the repo, the Docker file, the logs, or the browser. If both are empty, the page still shows the closest past tickets and says the model was not used. The service is expected to speak the common chat-completions format. It may not be reachable here.

## Approach

```mermaid
flowchart LR
  ui["Web page"] --> api["API"]
  api --> retrieve["Word search + meaning search + rerank"]
  retrieve --> judge["Language model"]
  api --> db[("Ticket database")]
  json["Ticket file"] -->|"clean"| db
  db --> retrieve
  retrieve --> chroma[("Search index on disk")]
```

A cleaning step reads the ticket file, tidies text, dates, tags, and duplicate ids, and writes them to MySQL. MySQL is the copy that is kept. On startup the API builds two searches: a word search (BM25) and a meaning search (a small embedding model, MiniLM). The meaning search is stored in a local Chroma folder and is rebuilt from MySQL whenever the tickets are reloaded. Spelling fixes run first, and a word is only changed to a word that already appears in the tickets.

The page has one mode, the resolution assistant. The agent does not pick a search method. Behind the page, the word search and the meaning search each return a short list. The lists are merged, duplicates are dropped, and a second model (a cross-encoder) reorders that combined list. The top few go to a language model through LangChain. The model must answer in a fixed shape: a clearer version of the question, a note when the question is vague or off topic, and matches marked high, medium, or low. Low matches and unknown ticket ids are dropped. High ranks above medium. If nothing useful remains, the status is "not enough of a match." If the model call fails, the retrieved tickets stay on the page and are labeled as a fallback. The page shows at most three of them. The top one that clears the confidence line is highlighted. The others use a second color.

## Tradeoffs

Word search is easy to explain and does not invent a match for a product that is not in the history. It misses a reworded question, and one shared word can look like a match. A meaning search helps with rewording, and it still needs a confidence line so a nearby integration ticket is not called the fix. Reordering a small candidate list is safer than adding the two scores together, because the scores are not on the same scale. The language model is the right place to rewrite a vague question, drop a weak neighbor, and draft a reply. It is the wrong place to search the whole history, and it was not trained on these tickets.

Calling the model on every search costs time and money, and the service may be down. That is why search always runs first, and why a failed model call still shows neighbors instead of an error page. Training a custom model is not available yet: there are no "this was the right ticket" labels, forty tickets would memorize the sample, and category labels are the wrong thing to learn.

MySQL in Docker is more machinery than a file for forty rows. It is the record worth keeping once fixes have to survive a restart. The web page stays on the host so it can reload while the API and the database stay put.

## What is not built yet

There is no feedback loop. The agent cannot mark a suggestion as useful or wrong, and nothing is stored about whether they used the old fix. The note the model writes when a question is vague is not that loop. It only describes the incoming text. The page also has no charts. It does not run a multi-step agent, and it does not use a cloud agent service or an evaluation harness. The items below are what more time, more history, or more budget would add. None of them are in this build.

### Feedback from agents

- Add a useful / wrong control on each suggestion, and record which ticket the agent actually used.
- Feed those marks into the labeled test set. Do not change the confidence line from a single click.
- Show the agent why a neighbor was held back, not only the ones that passed.
- Score new tickets when they arrive. Offer only the confident ones. The rest wait with no recommended fix.

### When the history and the traffic grow

- Keep this local setup while the history is small and one API process is enough.
- When daily volume or the number of past tickets outgrows one machine, move the search index and the model call to the cloud.
- AWS Bedrock AgentCore is one place to run that later assistant: a managed agent runtime, with Bedrock models, rather than a model process on the demo machine.
- Replace the small local embedding model with a stronger one, and put the vectors in a managed store instead of a folder on disk. The word search can stay as a check so a rare product name is not lost.
- Run more than one API copy only after the index is shared and the subscription key lives in a secret store.

### Charts

- Add simple charts for the things an agent lead would ask: how often there is no safe match, how sure the top match is, which categories come up, and which old tickets get reused.
- Keep the charts on the same page as the tickets, with the three suggestions still in their own scrolling list.
- Do not chart raw customer text.

### Agents and workflows

- Split the work into steps instead of one prompt: rewrite the question, search, check that the product exists in the history, draft a reply, then check the draft against policy.
- Call a second reviewer only when the first pass is unsure, rather than always calling the largest model.
- A workflow can run those steps in order and stop early when the history has no safe match.
- The workflow still does not send the customer reply. The agent edits and sends it.

### A proper test harness

- Keep today's scenario tests. Add a harness that replays a few hundred labeled tickets, including reworded questions, "not a billing problem" cases, and products that are not in the history.
- The harness should check two things: whether the right ticket is in the top three, and whether a wrong ticket was marked as a sure match. A change does not ship if the second number gets worse.
- Save real model replies and replay them in the harness so a test run does not depend on the live service.
- Run the harness on every change to the prompt, the confidence line, the embedding model, or the reranker.

### Sign-in, privacy, and safety

- Put the API behind company sign-in. An agent only sees their own customers' closed tickets.
- Remove the open reload button. Loading tickets goes through a reviewed job.
- Store the subscription key in a secret manager, with a spend cap and an alert before the cap is hit.
- Hide emails, phone numbers, and account ids before text is indexed, logged, or sent to the model. Keep a locked copy only where the agent must see the original.
- Delete the search index when the source ticket is deleted. Do not train on fixes that contain customer data without a review.
- Treat ticket text as untrusted. A customer cannot use the description to change the instructions or the answer shape.
- Check the draft reply so it cannot promise a refund, name another customer, or present a fallback neighbor as the fix.
- Record when a person overrode the ranking: the id they chose and the id the assistant had ranked first.
- Version the ticket set, the confidence lines, the prompt, and the model name together, so a result can be traced back.
- Require a review to change a confidence line or the prompt.
- Keep an audit row for each search: who asked, which ids were shown, and whether the agent used the fix. Store ids, not the raw ticket text.

### Watching it in production

- Time each stage: spelling, word search, meaning search, rerank, the model call, and fallback.
- Log how long it took, how many tokens it used, why it fell back, and whether it was confident.
- Alert when fallbacks rise, when the model returns nothing, when errors rise, or when spend nears the cap.
- Alert when "not enough of a match" rises. That can mean a new product, a broken index, or a confidence line that is suddenly too high.
- Back up MySQL. The search index can be rebuilt from it.
