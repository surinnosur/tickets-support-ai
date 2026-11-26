export type ApproachId = "tfidf" | "bm25" | "hybrid" | "cross_encoder" | "llm";

export interface Approach {
  id: ApproachId;
  label: string;
  implemented: boolean;
  summary: string;
  default_min_score: number | null;
}

export interface Scenario {
  id: string;
  group: "expected" | "fragile";
  title: string;
  subject: string;
  description: string;
  note: string;
}

export interface Match {
  ticket_id: string;
  score: number;
  above_threshold: boolean;
  keyword_overlap: number;
  category: string;
  subject: string;
  description: string;
  resolution_notes: string;
  tags: string[];
  status: string;
  created_at: string | null;
  matched_terms: string[];
  bm25_score?: number | null;
  dense_score?: number | null;
  rrf_score?: number | null;
  cross_encoder_score?: number | null;
  llm_relevance?: number | null;
  llm_why?: string | null;
  llm_reply?: string | null;
  llm?: LlmTicket | null;
}

export interface LlmTicket {
  relevance: "high" | "medium" | "low";
  why_similar: string;
  key_differences: string;
  resolution_used: string;
  resolution_snippet: string;
  suggested_next_steps: string[];
}

export interface LlmJudgment {
  status: "matches_found" | "insufficient_match";
  fallback: boolean;
  fallback_reason: string | null;
  summary: string;
  rewritten_query: string;
  query_issue: "none" | "vague" | "not_a_ticket" | "out_of_domain";
  query_feedback: string;
  recommended_action: string;
  customer_reply_draft: string;
  confidence_note: string;
}

export interface SearchResponse {
  approach: ApproachId;
  implemented: boolean;
  message: string | null;
  query_text: string;
  corrected_query: string | null;
  spelling_edits: { from: string; to: string }[];
  min_score: number | null;
  confident: boolean;
  no_good_match: boolean;
  model?: string | null;
  llm?: LlmJudgment | null;
  matches: Match[];
  other_matches?: Match[];
}

export interface Stats {
  tickets: number;
  categories: Record<string, number>;
  vocabulary: number;
  cleaning: {
    input_rows: number;
    dropped_missing: number;
    dropped_duplicate: number;
    blank_resolutions: number;
    unparseable_dates: number;
    tags_coerced_from_string: number;
    output_rows: number;
  } | null;
  indexed_fields: string[];
  excluded_from_index: string[];
  default_min_score: number;
}
