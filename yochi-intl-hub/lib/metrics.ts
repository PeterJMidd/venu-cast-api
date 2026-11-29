// Progress trends. computeMetrics is pure (tested); snapshotMetrics (server only) stores today's numbers for the
// whole business and per market in intl.daily_metrics.
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const DAY = 86400_000;
const melb = (d = new Date()) => d.toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
export const addDaysIso = (iso: string, n: number) => new Date(Date.parse(`${iso}T00:00:00Z`) + n * DAY).toISOString().slice(0, 10);

export const METRICS = {
  open: "Open tasks", overdue: "Overdue tasks", at_risk: "At risk or late", done_7d: "Done in the last 7 days", added_7d: "Added in the last 7 days",
  unassigned: "Without a person", waits_open: "Waiting on others", proposals_waiting: "Email proposals waiting", drafts_waiting: "Drafts waiting to send",
  overdue_filings: "Overdue filings", money_overdue: "Overdue invoices", decisions_waiting: "Decisions waiting",
} as const;
export type MetricKey = keyof typeof METRICS;
export type Metrics = Partial<Record<MetricKey, number>>;

type A = { market_id: string | null; status: string; due_date: string | null; risk: string | null; assignee_id: string | null; created_at: string; completed_at: string | null };
type Keyed = { market_id: string | null };

export function computeMetrics(today: string, d: { actions: A[]; waits: Keyed[]; proposals: Keyed[]; drafts: Keyed[]; filings: Keyed[]; money: Keyed[] }) {
  const out = new Map<string, Metrics>();
  const row = (k: string) => { let m = out.get(k); if (!m) { m = {}; out.set(k, m); } return m; };
  const bump = (mid: string | null, key: MetricKey) => { for (const k of ["ALL", ...(mid ? [mid] : [])]) { const m = row(k); m[key] = (m[key] ?? 0) + 1; } };
  const weekAgo = addDaysIso(today, -7);
  for (const a of d.actions) {
    for (const k of ["ALL", ...(a.market_id ? [a.market_id] : [])]) row(k);   // a market with no open work still gets a row of zeros
    const open = !["done", "cancelled"].includes(a.status);
    if (open) {
      bump(a.market_id, "open");
      if (a.due_date && a.due_date < today) bump(a.market_id, "overdue");
      if (a.risk === "at_risk" || a.risk === "late") bump(a.market_id, "at_risk");
      if (!a.assignee_id) bump(a.market_id, "unassigned");
    }
    if (a.status === "done" && a.completed_at && a.completed_at.slice(0, 10) > weekAgo) bump(a.market_id, "done_7d");
    if (a.created_at.slice(0, 10) > weekAgo) bump(a.market_id, "added_7d");
  }
  for (const w of d.waits) bump(w.market_id, "waits_open");
  for (const p of d.proposals) bump(p.market_id, "proposals_waiting");
  for (const x of d.drafts) bump(x.market_id, "drafts_waiting");
  for (const f of d.filings) bump(f.market_id, "overdue_filings");
  for (const f of d.money) bump(f.market_id, "money_overdue");
  // every metric present (0 rather than missing) so charts don't show gaps
  for (const m of out.values()) for (const k of Object.keys(METRICS) as MetricKey[]) if (k !== "decisions_waiting") m[k] ??= 0;
  return out;
}

export async function snapshotMetrics(db: Db) {
  const today = melb();
  const [{ data: actions }, { data: waits }, { data: proposals }, { data: drafts }, { data: filings }, { data: money }] = await Promise.all([
    selectAll((a, b) => db.from("actions").select("market_id,status,due_date,risk,assignee_id,created_at,completed_at").order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("waits").select("actions(market_id)").neq("status", "resolved").order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("proposals").select("market_id").eq("status", "pending").order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("email_drafts").select("actions(market_id)").eq("status", "draft").order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("events").select("market_id").eq("kind", "deadline").in("status", ["open", "in_progress"]).lt("starts_on", today).order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("fee_invoices").select("market_id").gt("outstanding", 0).gt("days_late", 0).order("invoice_number").range(a, b)).then((data) => ({ data })),
  ]);
  const viaAction = (rows: unknown[] | null) => ((rows ?? []) as { actions: { market_id: string | null } | null }[]).map((r) => ({ market_id: r.actions?.market_id ?? null }));
  const m = computeMetrics(today, { actions: (actions ?? []) as A[], waits: viaAction(waits), proposals: proposals ?? [], drafts: viaAction(drafts), filings: filings ?? [], money: money ?? [] });
  const { summariseDecisions } = await import("./decisioncount");
  const dec = await summariseDecisions(db).catch(() => null);
  if (dec) m.get("ALL")!.decisions_waiting = dec.total;
  const rows = [...m.entries()].map(([market_key, metrics]) => ({ day: today, market_key, metrics, updated_at: new Date().toISOString() }));
  const { error } = await db.from("daily_metrics").upsert(rows, { onConflict: "day,market_key" });
  if (error) throw new Error(`metrics: ${error.message}`);
  return rows.length;
}

// today vs the snapshot 7 days earlier (for the 7am update); null until a week of history exists
export async function weekOnWeek(db: Db) {
  const today = melb();
  const { data } = await db.from("daily_metrics").select("day,metrics").eq("market_key", "ALL").in("day", [today, addDaysIso(today, -7)]);
  const now = data?.find((r) => r.day === today)?.metrics as Metrics | undefined;
  const then = data?.find((r) => r.day === addDaysIso(today, -7))?.metrics as Metrics | undefined;
  if (!now || !then) return null;
  return Object.fromEntries((Object.keys(METRICS) as MetricKey[]).filter((k) => now[k] != null && then[k] != null)
    .map((k) => [METRICS[k], { now: now[k]!, week_ago: then[k]!, change: now[k]! - then[k]! }]));
}
