import { useEffect, useState, type ReactNode } from "react";
import { fetchApproaches, fetchScenarios, fetchStats, search } from "./api";
import type { Approach, Match, Scenario, SearchResponse, Stats } from "./types";

const RESULT_LIMIT = 3;
const SHORTLIST_SIZE = 5;
const FEATURED_WEAK_SPOTS = new Set(["nt4-snowflake", "ambiguous-duplicate", "boilerplate"]);

export function App() {
  const [approaches, setApproaches] = useState<Approach[]>([]);
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [useLlm, setUseLlm] = useState(true);
  const [subject, setSubject] = useState("");
  const [description, setDescription] = useState("");
  const [topN, setTopN] = useState(RESULT_LIMIT);
  const [minScore, setMinScore] = useState(0.7);
  const [activeScenario, setActiveScenario] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [shown, setShown] = useState(RESULT_LIMIT);
  const [scenarioNote, setScenarioNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchApproaches(), fetchScenarios(), fetchStats()])
      .then(([approachBody, scenarioBody, statsBody]) => {
        setApproaches(approachBody.approaches);
        setScenarios(scenarioBody.scenarios);
        setStats(statsBody);
        const assistant = approachBody.approaches[0];
        if (assistant?.default_min_score != null) {
          setMinScore(assistant.default_min_score);
        }
      })
      .catch((err: Error) => {
        setBootError(
          `Cannot reach the API (${err.message}). Start MySQL and uvicorn, then reload this page.`,
        );
      });
  }, []);

  async function runSearch(next?: {
    subject?: string;
    description?: string;
    note?: string | null;
    useLlm?: boolean;
  }) {
    const subjectValue = next?.subject ?? subject;
    const descriptionValue = next?.description ?? description;
    const llmOn = next?.useLlm ?? useLlm;
    setLoading(true);
    setError(null);
    if (next && next.note !== undefined) {
      setScenarioNote(next.note);
    }
    try {
      const wanted = Math.min(RESULT_LIMIT, Math.max(1, topN));
      const body = await search({
        subject: subjectValue,
        description: descriptionValue,
        approach: llmOn ? "llm" : "cross_encoder",
        top_n: llmOn ? wanted : SHORTLIST_SIZE,
        min_score: minScore,
      });
      setResult(body);
      setShown(wanted);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  }

  function toggleLlm() {
    const next = !useLlm;
    setUseLlm(next);
    if (result) {
      void runSearch({ useLlm: next });
    }
  }

  function applyScenario(scenario: Scenario) {
    setActiveScenario(scenario.id);
    setSubject(scenario.subject);
    setDescription(scenario.description);
    setScenarioNote(scenario.note);
    void runSearch({
      subject: scenario.subject,
      description: scenario.description,
      note: scenario.note,
    });
  }

  const selected = approaches[0];
  const modeLabel = useLlm ? (selected?.label ?? "Resolution assistant") : "Retrieval only";
  const otherHits = result ? otherMatches(result, shown) : [];
  const relatedHit =
    result?.llm && !result.llm.fallback && result.llm.status === "insufficient_match" &&
    result.llm.query_issue === "none" && result.matches.length === 0 &&
    otherHits[0]?.above_threshold
      ? otherHits[0]
      : null;

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col px-4 py-6 lg:px-8">
      <header className="mb-5 shrink-0">
        <p className="text-xs font-semibold uppercase tracking-[0.22em] text-teal-800">
          Support ticket similarity
        </p>
        <div className="mt-2 flex flex-wrap items-end justify-between gap-3">
          <h1 className="font-serif text-4xl text-stone-900">Similar past tickets</h1>
          <div className="flex items-center gap-3">
            <button
              type="button"
              role="switch"
              aria-checked={useLlm}
              aria-label="Use the language model"
              disabled={loading}
              onClick={toggleLlm}
              className="flex items-center gap-2 rounded-full border border-teal-900/20 bg-white/80 py-1 pl-3 pr-1 text-sm font-medium text-stone-800 disabled:opacity-60"
            >
              Language model
              <span
                className={`rounded-full px-3 py-0.5 text-xs font-semibold ${
                  useLlm ? "bg-teal-800 text-amber-50" : "bg-stone-300 text-stone-700"
                }`}
              >
                {useLlm ? "On" : "Off"}
              </span>
            </button>
            <span className="rounded-full bg-teal-800 px-3 py-1 text-sm font-medium text-amber-50">
              {modeLabel}
            </span>
          </div>
        </div>
        <p className="mt-3 max-w-3xl text-stone-700">
          Paste a new ticket. The assistant finds resolved history, rewrites the request when a
          language model is available, and shows how a past ticket was fixed. If the model cannot
          be called, the retrieved neighbors stay on the page and are labeled as a fallback.
          Resolution notes are for the agent. They are not part of the retrieval score.
        </p>
        <p className="mt-2 max-w-3xl text-sm text-stone-600">
          <strong>How it finds matches:</strong> it combines exact keyword matching (BM25) with
          meaning-based matching, so tickets worded differently still surface, then a second
          ranker re-reads the shortlist side by side with your ticket. With the language model on,
          it also assesses which ones are relevant and explains its choices.
        </p>
        {stats && (
          <div className="mt-3 flex flex-wrap gap-2 text-xs text-stone-600">
            <span className="rounded-full bg-white/70 px-2 py-1">{stats.tickets} tickets in MySQL</span>
            <span className="rounded-full bg-white/70 px-2 py-1">{stats.vocabulary} indexed terms</span>
            <span className="rounded-full bg-white/70 px-2 py-1">
              indexed: {stats.indexed_fields.join(", ")}
            </span>
            <span className="rounded-full bg-white/70 px-2 py-1">
              not indexed: {stats.excluded_from_index.join(", ")}
            </span>
          </div>
        )}
        {bootError && <p className="mt-3 text-sm text-red-800">{bootError}</p>}
      </header>

      <div className="grid flex-1 items-start gap-5 lg:grid-cols-[minmax(320px,420px)_1fr]">
        <form
          className="flex flex-col gap-3 rounded-3xl border border-white/70 bg-white/80 p-5 shadow-lg shadow-stone-900/5 backdrop-blur"
          onSubmit={(event) => {
            event.preventDefault();
            setActiveScenario(null);
            void runSearch({ subject, description, note: null });
          }}
        >
          <ScenarioList
            title="Example tickets"
            scenarios={scenarios.filter((item) => item.group === "expected")}
            activeId={activeScenario}
            onPick={applyScenario}
          />
          <ScenarioList
            title="Challenging examples"
            scenarios={scenarios.filter((item) => FEATURED_WEAK_SPOTS.has(item.id))}
            activeId={activeScenario}
            onPick={applyScenario}
          />
          <label className="text-sm font-medium text-stone-800" htmlFor="subject">
            Subject
          </label>
          <textarea
            id="subject"
            className="min-h-20 rounded-2xl border border-stone-200 bg-amber-50/60 px-3 py-2 text-stone-900 outline-none ring-teal-700 focus:ring-2"
            value={subject}
            onChange={(event) => setSubject(event.target.value)}
          />
          <label className="text-sm font-medium text-stone-800" htmlFor="description">
            Description
          </label>
          <textarea
            id="description"
            className="min-h-28 rounded-2xl border border-stone-200 bg-amber-50/60 px-3 py-2 text-stone-900 outline-none ring-teal-700 focus:ring-2"
            value={description}
            onChange={(event) => setDescription(event.target.value)}
          />
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-sm font-medium text-stone-800" htmlFor="topn">
                Top matches
              </label>
              <input
                id="topn"
                className="mt-1 w-full rounded-xl border border-stone-200 bg-white px-3 py-2"
                type="number"
                min={1}
                max={RESULT_LIMIT}
                value={topN}
                onChange={(event) => setTopN(Number(event.target.value))}
              />
            </div>
            <div>
              <label className="text-sm font-medium text-stone-800" htmlFor="minscore">
                Confidence cut
              </label>
              <input
                id="minscore"
                className="mt-1 w-full rounded-xl border border-stone-200 bg-white px-3 py-2"
                type="number"
                min={0}
                step={0.01}
                value={minScore}
                onChange={(event) => setMinScore(Number(event.target.value))}
              />
            </div>
          </div>
          <button
            className="mt-1 rounded-2xl bg-teal-800 px-4 py-3 font-semibold text-amber-50 disabled:opacity-60"
            type="submit"
            disabled={loading}
          >
            {loading ? "Searching…" : "Find similar tickets"}
          </button>
        </form>

        <section
          className="flex min-h-80 flex-col rounded-3xl border border-teal-900/10 bg-stone-950/95 text-amber-50 shadow-xl shadow-teal-950/20"
          aria-live="polite"
        >
          <div className="p-5">
          {!result && !error && (
            <p className="text-amber-100/70">Pick a scenario or paste a ticket. Nothing has been searched yet.</p>
          )}
          {error && <p className="text-red-200">{error}</p>}
          {result && !result.implemented && (
            <Banner tone="warn">
              <strong>{selected?.label} is not built.</strong>
              <p className="mt-1">{result.message}</p>
            </Banner>
          )}
          {result?.llm?.fallback && (
            <Banner tone="warn">
              <strong>The language model was unavailable. Showing the retrieved ranking.</strong>
              <p className="mt-1">{result.llm.summary}</p>
              <p className="mt-1">{result.llm.confidence_note}</p>
            </Banner>
          )}
          {result?.llm && !result.llm.fallback && result.llm.rewritten_query && (
            <Banner tone="note">
              <strong>Rewritten query. </strong>
              {result.llm.rewritten_query}
            </Banner>
          )}
          {result?.llm && !result.llm.fallback && result.llm.query_issue !== "none" && (
            <Banner tone="warn">
              <strong>{queryIssueLabel(result.llm.query_issue)}</strong>
              {result.llm.query_feedback && <p className="mt-1">{result.llm.query_feedback}</p>}
            </Banner>
          )}
          {result?.llm && !result.llm.fallback && (result.llm.summary || result.llm.recommended_action) && (
            <Banner tone={result.confident ? "ok" : "note"}>
              {result.llm.summary && <p>{result.llm.summary}</p>}
              {result.llm.recommended_action && (
                <p className="mt-2">
                  <strong>Recommended action. </strong>
                  {result.llm.recommended_action}
                </p>
              )}
              {result.llm.confidence_note && <p className="mt-2">{result.llm.confidence_note}</p>}
              {result.llm.customer_reply_draft && (
                <p className="mt-2">
                  <strong>Draft reply. </strong>
                  {result.llm.customer_reply_draft}
                </p>
              )}
            </Banner>
          )}
          {result && result.implemented && result.no_good_match && !result.llm?.summary && (
            <Banner tone="warn">
              {result.message ? (
                <>
                  <strong>{result.message}</strong>
                  {result.matches.length > 0 && (
                    <p className="mt-1">
                      The tickets below are the closest neighbors. They did not clear the cut
                      {result.min_score != null ? ` (${result.min_score})` : ""}. Do not copy a
                      resolution from them.
                    </p>
                  )}
                </>
              ) : (
                <>
                  No historical ticket cleared the confidence cut
                  {result.min_score != null ? ` (${result.min_score})` : ""}. Do not copy a
                  resolution from a loose neighbor.
                </>
              )}
            </Banner>
          )}
          {result && result.spelling_edits.length > 0 && (
            <Banner tone="note">
              Spelling adjusted before search:{" "}
              {result.spelling_edits.map((edit) => `${edit.from} → ${edit.to}`).join(", ")}
            </Banner>
          )}
          {result?.model && result.implemented && (
            <p className="mb-3 text-xs uppercase tracking-wide text-amber-100/60">Model: {result.model}</p>
          )}
          {scenarioNote && result && <Banner tone="note">{scenarioNote}</Banner>}
          {result && result.matches.slice(0, shown).map((hit, index) => {
            const best = index === 0 && hit.above_threshold;
            return (
            <article
              className={
                best
                  ? "mb-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-stone-900"
                  : "mb-3 rounded-2xl border border-slate-600 bg-slate-800/90 p-4 text-slate-100"
              }
              key={hit.ticket_id}
            >
              <header className="flex items-baseline justify-between gap-3">
                <h3 className="text-lg font-semibold">
                  <span
                    className={
                      best
                        ? "mr-2 rounded-full bg-teal-800 px-2 py-0.5 text-xs font-sans font-semibold uppercase tracking-wide text-amber-50"
                        : "mr-2 rounded-full bg-slate-600 px-2 py-0.5 text-xs font-sans font-semibold uppercase tracking-wide text-slate-100"
                    }
                  >
                    {best ? "Best match" : "Other match"}
                  </span>
                  {hit.ticket_id} · {hit.subject}
                </h3>
                <div className={`shrink-0 font-mono text-xs ${best ? "text-stone-600" : "text-slate-300"}`}>
                  {hit.score.toFixed(3)}
                  {hit.above_threshold ? "" : " · below cut"}
                </div>
              </header>
              <div className={`my-2 h-1.5 overflow-hidden rounded-full ${best ? "bg-stone-300" : "bg-slate-600"}`}>
                <span
                  className={`block h-full ${best ? "bg-teal-700" : "bg-slate-400"}`}
                  style={{ width: barWidth(hit.score, result.min_score) }}
                />
              </div>
              <p className={`text-sm ${best ? "text-stone-600" : "text-slate-300"}`}>
                {hit.category} · {hit.status}
                {hit.created_at ? ` · ${hit.created_at}` : ""} · keyword overlap{" "}
                {hit.keyword_overlap.toFixed(2)}
              </p>
              <p className="mt-2">{hit.description}</p>
              {hit.llm && (
                <div className={`mt-3 rounded-2xl p-3 text-sm ${best ? "bg-white/80" : "bg-slate-900/70"}`}>
                  <p>
                    <strong className="capitalize">{hit.llm.relevance} confidence. </strong>
                    {hit.llm.why_similar}
                  </p>
                  {hit.llm.key_differences && (
                    <p className="mt-2">
                      <strong>Differences. </strong>
                      {hit.llm.key_differences}
                    </p>
                  )}
                  {hit.llm.resolution_used && (
                    <p className="mt-2">
                      <strong>Resolution used. </strong>
                      {hit.llm.resolution_used}
                    </p>
                  )}
                  {hit.llm.resolution_snippet && (
                    <p className="mt-2">
                      <strong>From the notes. </strong>
                      {hit.llm.resolution_snippet}
                    </p>
                  )}
                  {hit.llm.suggested_next_steps.length > 0 && (
                    <>
                      <p className="mt-2 font-semibold">Next steps</p>
                      <ul className="mt-1 list-disc pl-5">
                        {hit.llm.suggested_next_steps.map((step) => (
                          <li key={step}>{step}</li>
                        ))}
                      </ul>
                    </>
                  )}
                </div>
              )}
              <div className={`mt-3 rounded-2xl p-3 text-sm ${best ? "bg-teal-800 text-amber-50" : "bg-slate-900/80"}`}>
                <strong>How it was resolved. </strong>
                {hit.resolution_notes || "No resolution notes on this ticket."}
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                {hit.matched_terms.map((term) => (
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs ${best ? "bg-teal-800 text-amber-50" : "bg-slate-600"}`}
                    key={term}
                  >
                    {term}
                  </span>
                ))}
                {hit.tags.map((tag) => (
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs ${best ? "bg-amber-200 text-stone-800" : "bg-slate-700"}`}
                    key={tag}
                  >
                    {tag}
                  </span>
                ))}
              </div>
            </article>
            );
          })}
          {relatedHit && (
            <article className="mt-4 rounded-2xl border border-amber-200/40 bg-slate-800/90 p-4 text-slate-100">
              <h3 className="text-lg font-semibold">Related ticket for review: {relatedHit.ticket_id} · {relatedHit.subject}</h3>
              <p className="mt-2 text-sm text-amber-100">
                The search found this related ticket, but the language model did not confirm it as a
                match. A high search score does not mean its resolution applies.
              </p>
              <p className="mt-2">{relatedHit.description}</p>
              <div className="mt-3 rounded-2xl bg-slate-900/80 p-3 text-sm">
                <strong>How it was resolved. </strong>
                {relatedHit.resolution_notes || "No resolution notes on this ticket."}
              </div>
            </article>
          )}
          {result && <OtherMatches hits={relatedHit ? otherHits.slice(1) : otherHits} />}
          </div>
        </section>
      </div>
    </div>
  );
}

function Banner({ tone, children }: { tone: "warn" | "ok" | "note"; children: ReactNode }) {
  const toneClass =
    tone === "ok"
      ? "border-teal-200/40 bg-teal-800/80 text-teal-50"
      : tone === "warn"
        ? "border-amber-200/40 bg-amber-800/70 text-amber-50"
        : "border-amber-50/20 bg-amber-50/10 text-amber-50";
  return <div className={`mb-3 rounded-2xl border px-3 py-2 text-sm ${toneClass}`}>{children}</div>;
}

function queryIssueLabel(issue: string): string {
  if (issue === "vague") return "The query is too vague.";
  if (issue === "not_a_ticket") return "This is not a support ticket.";
  if (issue === "out_of_domain") return "This is outside the support domain.";
  return "The query needs a closer look.";
}

function otherMatches(result: SearchResponse, shown: number): Match[] {
  return [...result.matches.slice(shown), ...(result.other_matches ?? [])];
}

function OtherMatches({ hits }: { hits: Match[] }) {
  if (hits.length === 0) {
    return null;
  }
  return (
    <details className="mt-4 rounded-2xl border border-slate-600 bg-slate-900/70 p-3">
      <summary className="cursor-pointer text-sm font-semibold text-slate-200">
        {hits.length} other retrieved {hits.length === 1 ? "ticket" : "tickets"}
      </summary>
      <p className="mt-2 text-xs text-amber-100">These tickets may not be relevant; review them before using their resolutions.</p>
      <div className="mt-3 flex flex-col gap-2">
        {hits.map((hit) => (
          <details className="rounded-xl bg-slate-800/90 p-3 text-slate-100" key={hit.ticket_id}>
            <summary className="cursor-pointer text-sm">
              <span className="font-semibold">
                {hit.ticket_id} · {hit.subject}
              </span>
              <span className="ml-2 font-mono text-xs text-slate-300">
                retrieval {(hit.cross_encoder_score ?? hit.score).toFixed(3)}
              </span>
            </summary>
            <p className="mt-2 text-xs text-slate-300">
              {hit.category} · {hit.status}
              {hit.created_at ? ` · ${hit.created_at}` : ""}
            </p>
            <p className="mt-2 text-sm">{hit.description}</p>
            <div className="mt-2 rounded-xl bg-slate-900/80 p-3 text-sm">
              <strong>How it was resolved. </strong>
              {hit.resolution_notes || "No resolution notes on this ticket."}
            </div>
          </details>
        ))}
      </div>
    </details>
  );
}

function barWidth(score: number, cut: number | null): string {
  const scale = cut != null && cut > 0 ? cut * 2 : 1;
  return `${Math.min(100, Math.round((score / scale) * 100))}%`;
}

function ScenarioList({
  title,
  scenarios,
  activeId,
  onPick,
}: {
  title: string;
  scenarios: Scenario[];
  activeId: string | null;
  onPick: (scenario: Scenario) => void;
}) {
  if (scenarios.length === 0) {
    return null;
  }
  return (
    <div>
      <h2 className="text-xs font-semibold uppercase tracking-wide text-stone-500">{title}</h2>
      <div className="mt-2 flex flex-wrap gap-2">
        {scenarios.map((scenario) => (
          <button
            key={scenario.id}
            type="button"
            className={
              scenario.id === activeId
                ? "rounded-full bg-teal-800 px-3 py-1 text-sm text-amber-50"
                : "rounded-full bg-stone-200/80 px-3 py-1 text-sm text-stone-800"
            }
            onClick={() => onPick(scenario)}
          >
            {scenario.title}
          </button>
        ))}
      </div>
    </div>
  );
}
