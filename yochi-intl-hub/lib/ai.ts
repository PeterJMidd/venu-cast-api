// Metered Claude client (server only). Every Hub AI call goes through claude("<job>"), which records the tokens each
// call used in intl.ai_usage (job, model, input / output / cache tokens, estimated cost), so Health, the daily check and
// scripts/ai-usage.ts can show where the API spend goes. Recording never changes or delays the response.
import Anthropic from "@anthropic-ai/sdk";

// Vercel's waitUntil, read from the request context directly (importing @vercel/functions here would pull its websocket
// module into pages that import a lib using this file); outside Vercel there is none and the promise simply runs
const waitUntil = (p: Promise<unknown>) =>
  (globalThis as Record<symbol, { get?: () => { waitUntil?: (p: Promise<unknown>) => void } } | undefined>)[Symbol.for("@vercel/request-context")]?.get?.()?.waitUntil?.(p);

// Which model each job uses: one place to move a job to a different model. Anything not listed uses Sonnet.
// (1-Dec-26, to cut API spend - Peter: "the scanning and retrieving should be low level ... why use Opus") No job uses
// Opus. Haiku scans, retrieves, matches and extracts; Sonnet writes and judges (plans, "Do it", the 7am update, the
// Monday briefing, compliance dates, playbooks, the agreements tracker, risk, done detection, recommendations).
const HAIKU = "claude-haiku-5-5", SONNET = "claude-sonnet-5-5";
const MODELS: Record<string, string> = {
  // Haiku: scanning and retrieval
  emailscan: HAIKU,                        // email triage: is it international, which task, any new work
  research: HAIKU,                         // the research agent's look-ups (agreements, filings, WHT certificates, late terms, compliance dates)
  sourcecheck: HAIKU,                      // first pass on a SharePoint document: is it international at all?
  feeverify: HAIKU, filingfind: HAIKU, whtfind: HAIKU, lateinterest: HAIKU,   // turning research notes into rows
  firmsuggest: HAIKU, xeromatch: HAIKU, proposaltriage: HAIKU, proposalmerge: HAIKU, docfold: HAIKU,   // matching and de-duplicating
  auditmatch: HAIKU,                       // audit checklist: which SharePoint file is the saved copy
  docread: HAIKU,                          // read_document: answering one question from one PDF/Office file (agent tool)
  // Sonnet: writing and judgement
  agent: SONNET, agentbatch: SONNET,       // task plans and "Do it" (one task or a batch), Ask the Hub, playbooks
  sourcesync: SONNET, sourcetracker: SONNET,   // full review of a relevant document; the signed agreements tracker
  briefing: SONNET, execupdate: SONNET, obligationverify: SONNET,
  riskradar: SONNET, donedetect: SONNET, recommend: SONNET, hygiene: SONNET, workload: SONNET,
  waits: SONNET, learning: SONNET, pnl: SONNET, review: SONNET,
  auditchecklist: SONNET,                  // audit checklist: turning the legal research into tick-box items
};
export const modelFor = (job: string) => MODELS[job] ?? SONNET;
// server-side fallback on a refusal: used with Opus only (Haiku has none)
export const fallbackFor = (model: string): { betas?: ["server-side-fallback-2026-07-01"]; fallbacks?: "default" } =>
  model.startsWith("claude-opus") ? { betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" } : {};

// US$ per million tokens (input, output, cache read, cache write 5-min) - from the Claude models table, Dec 2026
const PRICE: Record<string, [number, number, number, number]> = {
  "claude-opus-5-5": [4, 20, 0.2, 5],
  "claude-sonnet-5-5": [2, 10, 0.1, 2.5],
  "claude-haiku-5-5": [0.1, 0.5, 0.01, 0.125],
};
export type Usage = { input: number; output: number; cache_read: number; cache_write: number };
export function costOf(model: string, u: Usage) {
  const p = PRICE[Object.keys(PRICE).find((k) => model.startsWith(k)) ?? "claude-opus-5-5"];
  return (u.input * p[0] + u.output * p[1] + u.cache_read * p[2] + u.cache_write * p[3]) / 1e6;
}

// usage from a Messages API response body: JSON, or the server-sent events of a streamed call
export function usageOf(body: string): { model: string; usage: Usage } | null {
  const u: Usage = { input: 0, output: 0, cache_read: 0, cache_write: 0 };
  let model = "";
  const take = (x: Record<string, number> | undefined, outOnly = false) => {
    if (!x) return;
    if (!outOnly) {
      u.input = x.input_tokens ?? u.input;
      u.cache_read = x.cache_read_input_tokens ?? u.cache_read;
      u.cache_write = x.cache_creation_input_tokens ?? u.cache_write;
    }
    u.output = x.output_tokens ?? u.output;
  };
  const t = body.trimStart();
  if (t.startsWith("{")) {
    try { const j = JSON.parse(t); model = j.model ?? ""; take(j.usage); } catch { return null; }
  } else {
    for (const line of t.split("\n")) {
      if (!line.startsWith("data:")) continue;
      try {
        const j = JSON.parse(line.slice(5));
        if (j.type === "message_start") { model = j.message?.model ?? model; take(j.message?.usage); }
        else if (j.type === "message_delta") take(j.usage, !j.usage?.input_tokens);
      } catch { /* partial line */ }
    }
  }
  return model ? { model, usage: u } : null;
}

async function record(job: string, res: Response, started: number) {
  try {
    const body = await res.text();
    const base = process.env.NEXT_PUBLIC_SUPABASE_URL, key = process.env.SUPABASE_SERVICE_ROLE_KEY;
    if (!base || !key) return;
    const got = usageOf(body);
    const row = got
      ? { job, model: got.model, ...got.usage, cost_usd: Number(costOf(got.model, got.usage).toFixed(5)), ms: Date.now() - started, status: res.status }
      : { job, model: null, input: 0, output: 0, cache_read: 0, cache_write: 0, cost_usd: 0, ms: Date.now() - started, status: res.status,
          error: (() => { try { return JSON.parse(body)?.error?.message?.slice(0, 300) ?? null; } catch { return body.slice(0, 300) || null; } })() };
    await fetch(`${base}/rest/v1/ai_usage`, {
      method: "POST", cache: "no-store",
      headers: { apikey: key, Authorization: `Bearer ${key}`, "Content-Type": "application/json", "Content-Profile": "intl", Prefer: "return=minimal" },
      body: JSON.stringify(row),
    });
  } catch (e) {
    console.error("[ai_usage]", e instanceof Error ? e.message : e);
  }
}

// The gate (intl.ai_gate()): AI calls stop when the master pause is on ('ai_paused') or once today's metered spend
// (Melbourne day) reaches the daily cap ('ai_daily_cap_usd'). Read at most once a minute per server instance; if the
// gate can't be read, calls go ahead.
export type Gate = { paused: boolean; cap: number; spent_today: number };
export const gateReason = (g: Gate | null) =>
  !g ? null : g.paused ? "paused" : g.cap > 0 && g.spent_today >= g.cap ? `daily cap reached (US$${g.spent_today.toFixed(2)} of US$${g.cap})` : null;
let gateCache: { at: number; reason: string | null } | null = null;
export async function aiPaused(): Promise<string | null> {
  if (gateCache && Date.now() - gateCache.at < 60_000) return gateCache.reason;
  const base = process.env.NEXT_PUBLIC_SUPABASE_URL, key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  let reason: string | null = null;
  try {
    const r = await fetch(`${base}/rest/v1/rpc/ai_gate`, { method: "POST", cache: "no-store", headers: { apikey: key!, Authorization: `Bearer ${key}`, "Content-Profile": "intl", "Content-Type": "application/json" }, body: "{}" });
    if (r.ok) { const g = (await r.json()) as Gate; reason = gateReason({ paused: !!g.paused, cap: Number(g.cap) || 0, spent_today: Number(g.spent_today) || 0 }); }
  } catch { /* unreadable: go ahead */ }
  gateCache = { at: Date.now(), reason };
  return reason;
}
export class AiPausedError extends Error {
  constructor(reason: string) { super(`The Hub's AI is on hold: ${reason} (to save API spend)`); }
}

export function claude(job: string) {
  return new Anthropic({
    fetch: async (url: RequestInfo | URL, init?: RequestInit) => {
      const hold = await aiPaused();
      if (hold) throw new AiPausedError(hold);
      const started = Date.now();
      const res = await fetch(url, init);
      if (/\/v1\/messages(\?|$)/.test(String(url))) {
        const p = record(job, res.clone(), started);
        try { waitUntil(p); } catch { /* not on Vercel (scripts): the promise still runs */ }
      }
      return res;
    },
  });
}

// Health / daily check / report: the spend by job over a period, and whether the account's usage limit was hit
export type UsageRow = { at: string; job: string; model: string | null; input: number; output: number; cache_read: number; cache_write: number; cost_usd: number | string; status: number | null; error: string | null };
export function summariseSpend(rows: UsageRow[]) {
  const by = new Map<string, { job: string; calls: number; cost: number; input: number; output: number; models: Set<string> }>();
  let total = 0, failed = 0, limitAt: string | null = null;
  for (const r of rows) {
    const c = Number(r.cost_usd) || 0;
    total += c;
    if ((r.status ?? 200) >= 400) { failed++; if (/usage limit/i.test(r.error ?? "") && (!limitAt || r.at > limitAt)) limitAt = r.at; }
    const g = by.get(r.job) ?? { job: r.job, calls: 0, cost: 0, input: 0, output: 0, models: new Set<string>() };
    g.calls++; g.cost += c; g.input += r.input + r.cache_read + r.cache_write; g.output += r.output; if (r.model) g.models.add(r.model);
    by.set(r.job, g);
  }
  const jobs = [...by.values()].sort((a, b) => b.cost - a.cost).map((g) => ({ ...g, models: [...g.models] }));
  return { total, calls: rows.length, failed, limitAt, jobs };
}
// the Melbourne calendar date of a timestamp (the cap and the AI spend page count by Melbourne day)
export const melbDay = (iso: string) => new Date(iso).toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
export function spendByDay(rows: Pick<UsageRow, "at" | "cost_usd">[]) {
  const m = new Map<string, { day: string; cost: number; calls: number }>();
  for (const r of rows) {
    const d = melbDay(r.at);
    const g = m.get(d) ?? { day: d, cost: 0, calls: 0 };
    g.cost += Number(r.cost_usd) || 0; g.calls++;
    m.set(d, g);
  }
  return [...m.values()].sort((a, b) => a.day.localeCompare(b.day));
}
// what each metered job is, in the Hub's words (AI spend page, 7am update)
export const JOB_LABEL: Record<string, string> = {
  agent: "Task agent (Do it, plans, Ask, playbooks)", agentbatch: "Task agent batches", research: "Research look-ups", auditchecklist: "Audit checklist drafting", auditmatch: "Audit evidence matching", docread: "Document reading", sourcetracker: "Agreements tracker review", emailscan: "Email triage", sourcesync: "Document reviews", sourcecheck: "Document first pass",
  riskradar: "Delivery-risk ratings", donedetect: "Done detection", recommend: "Recommendations", hygiene: "Task tidy-ups", workload: "Workload balancing",
  proposalmerge: "Folding repeat proposals", proposaltriage: "Stale-proposal check", docfold: "Folding document findings", waits: "Chase drafts",
  learning: "Learning loop", briefing: "Monday briefing", execupdate: "7am update", obligationverify: "Compliance-date checks", feeverify: "Fee checks",
  filingfind: "Finding filed copies", whtfind: "Finding WHT certificates", lateinterest: "Late-payment interest", firmsuggest: "Firm suggestions",
  xeromatch: "Xero name matching", pnl: "P&L packs", review: "Monthly reviews",
};
export const jobLabel = (job: string) => JOB_LABEL[job] ?? job;
export const usd = (n: number) => `US$${n < 10 ? n.toFixed(2) : Math.round(n).toLocaleString("en-AU")}`;
