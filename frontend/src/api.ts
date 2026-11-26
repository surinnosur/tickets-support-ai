import type { Approach, Scenario, SearchResponse, Stats } from "./types";

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export function fetchApproaches(): Promise<{ approaches: Approach[]; default: string }> {
  return getJson("/api/approaches");
}

export function fetchScenarios(): Promise<{ scenarios: Scenario[] }> {
  return getJson("/api/scenarios");
}

export function fetchStats(): Promise<Stats> {
  return getJson("/api/stats");
}

export async function search(body: {
  subject: string;
  description: string;
  approach: string;
  top_n: number;
  min_score: number;
}): Promise<SearchResponse> {
  const response = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = (await response.json()) as SearchResponse & { detail?: string };
  if (!response.ok) {
    throw new Error(payload.detail || `${response.status} ${response.statusText}`);
  }
  return payload;
}
