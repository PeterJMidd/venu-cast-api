// Server-side summary of what is waiting for a decision (the Decisions page's sources),
// for the weekly briefing and the daily digest.
import type { sbAdmin } from "./supabase/server";
import { isFeeNoise } from "./feenoise";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
type F = { kind: string; title: string; decision: string | null; hub?: { next_due?: string | null } | null;
  official?: { next_due?: string | null; severity?: string; tracked?: string | null; note?: string | null } };

export type DecisionSummary = {
  total: number;
  groups: Record<string, number>;
  urgent: { market_id: string | null; title: string; severity: string; act_by: string | null; detail: string }[];
  wrong_dates: { market_id: string | null; title: string; hub: string | null; verified: string | null }[];
  obligations: { total: number; verified: number };
};

const latest = <T extends { market_id: string | null; created_at: string }>(rows: T[]) => {
  const seen = new Set<string>();
  return [...rows].sort((a, b) => b.created_at.localeCompare(a.created_at)).filter((r) => { const k = r.market_id ?? "GRP"; if (seen.has(k)) return false; seen.add(k); return true; });
};

export async function summariseDecisions(db: Db): Promise<DecisionSummary> {
  const [{ data: ov }, { data: fv }, { count: terms }, { count: props }, { count: contacts }, { data: obs }] = await Promise.all([
    db.from("obligation_verifications").select("market_id,created_at,findings").eq("status", "done"),
    db.from("fee_verifications").select("market_id,created_at,findings,executed").eq("status", "done"),
    db.from("late_payment_terms").select("market_id", { count: "exact", head: true }).eq("status", "proposed"),
    db.from("proposals").select("id", { count: "exact", head: true }).eq("status", "pending"),
    db.from("contacts").select("id", { count: "exact", head: true }).eq("approved", false),
    db.from("obligations").select("needs_verification").eq("is_active", true),
  ]);
  const groups: Record<string, number> = {};
  const add = (g: string, n = 1) => { if (n) groups[g] = (groups[g] ?? 0) + n; };
  const urgent: DecisionSummary["urgent"] = [];
  const wrong: DecisionSummary["wrong_dates"] = [];
  for (const r of latest((ov ?? []) as { market_id: string | null; created_at: string; findings: F[] }[])) for (const f of r.findings ?? []) {
    if (f.decision || ["match", "internal"].includes(f.kind)) continue;
    if (f.kind === "urgent") {
      if (f.official?.tracked) continue;
      add("Urgent problems");
      urgent.push({ market_id: r.market_id, title: f.title, severity: f.official?.severity ?? "high", act_by: f.official?.next_due ?? null, detail: (f.official?.note ?? "").slice(0, 300) });
    } else {
      add("Compliance dates");
      if (f.kind === "difference") wrong.push({ market_id: r.market_id, title: f.title, hub: f.hub?.next_due ?? null, verified: f.official?.next_due ?? null });
    }
  }
  for (const r of latest((fv ?? []) as { market_id: string | null; created_at: string; executed: boolean | null; findings: (F & { agreement?: { rate_pct?: number | null; amount?: number | null; basis?: string | null } })[] }[]))
    add("Fee terms vs agreements", r.executed === false ? ((r.findings ?? []).some((f) => !f.decision && f.kind !== "match") ? 1 : 0) : (r.findings ?? []).filter((f) => !isFeeNoise(f)).length);
  add("Late-payment terms", terms ?? 0);
  const { data: srcs } = await selectAll((a, b) => db.from("source_reviews").select("findings").order("id").range(a, b)).then((data) => ({ data }));
  add("From documents", (srcs ?? []).reduce((a, r) => a + ((r.findings ?? []) as { decision: string | null }[]).filter((f) => !f.decision).length, 0));
  add("Tasks proposed from email", props ?? 0);
  add("Suggested contacts", contacts ?? 0);
  const { count: looksDone } = await db.from("completion_checks").select("id", { count: "exact", head: true }).eq("status", "pending");
  add("Tasks that look done", looksDone ?? 0);
  const { count: tidy } = await db.from("hygiene_findings").select("id", { count: "exact", head: true }).eq("status", "pending");
  const { count: merges } = await db.from("contact_merges").select("id", { count: "exact", head: true }).eq("status", "pending");
  add("Duplicate contacts", merges ?? 0);
  const { count: firmsugg } = await db.from("firm_suggestions").select("id", { count: "exact", head: true }).eq("status", "pending");
  add("Suggested firms", firmsugg ?? 0);
  const { count: xnames } = await db.from("xero_name_suggestions").select("id", { count: "exact", head: true }).eq("status", "pending");
  add("Xero supplier names", xnames ?? 0);
  add("Task tidy-ups", tidy ?? 0);
  const rank: Record<string, number> = { critical: 0, high: 1, medium: 2 };
  urgent.sort((a, b) => (rank[a.severity] ?? 1) - (rank[b.severity] ?? 1) || (a.act_by ?? "9").localeCompare(b.act_by ?? "9"));
  return { total: Object.values(groups).reduce((a, b) => a + b, 0), groups, urgent, wrong_dates: wrong,
    obligations: { total: obs?.length ?? 0, verified: (obs ?? []).filter((o) => !o.needs_verification).length } };
}
