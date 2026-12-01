// Read-only: are the cheaper models working? Failures since the switch, and what email triage / done detection / risk
// produced on Haiku and Sonnet compared with the days before.
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
const SWITCH = process.env.SINCE ?? "2026-11-30T21:06:00Z";
async function main() {
  const db = sbAdmin();
  const { data: fails } = await db.from("ai_usage").select("at,job,model,status,error").gte("at", SWITCH).gte("status", 400);
  console.log("failed AI calls since switch:", fails?.length ?? 0, JSON.stringify((fails ?? []).slice(0, 5)));
  const { data: hb } = await db.from("job_heartbeats").select("job,last_ok,last_error,last_finish").in("job", ["email", "agents", "steps", "notify", "asana", "exec"]);
  for (const h of hb ?? []) console.log("job", h.job.padEnd(7), h.last_ok ? "ok " : "FAIL", (h.last_finish ?? "").slice(11, 16), (h.last_error ?? "").slice(0, 120));
  const { data: dbe } = await db.from("db_errors").select("at,target,code,message").gte("at", SWITCH);
  console.log("database errors since switch:", dbe?.length ?? 0, JSON.stringify((dbe ?? []).slice(0, 3)));
  const { data: ef } = await db.from("email_drop_files").select("outcome").gte("created_at", SWITCH);
  const o = (ef ?? []).reduce<Record<string, number>>((a, r) => ({ ...a, [r.outcome]: (a[r.outcome] ?? 0) + 1 }), {});
  console.log("email files since switch:", JSON.stringify(o));
  // triage outcome mix: before (last 7 days, pre-switch, excluding the history import day) vs after
  const mix = (rows: { relevance: number; status: string }[]) => {
    const n = rows.length || 1;
    const rel = rows.filter((r) => r.relevance > 0).length;
    const s = rows.reduce<Record<string, number>>((a, r) => ({ ...a, [r.status]: (a[r.status] ?? 0) + 1 }), {});
    return `${rows.length} emails, ${Math.round((rel / n) * 100)}% international, ${JSON.stringify(s)}`;
  };
  const after = await selectAll<{ relevance: number; status: string; created_at: string; subject: string; summary: string | null }>((a, b) => db.from("email_items").select("relevance,status,created_at,subject,summary").gte("created_at", SWITCH).order("id").range(a, b) as never);
  const before = await selectAll<{ relevance: number; status: string; received_at: string }>((a, b) => db.from("email_items").select("relevance,status,received_at").gte("created_at", "2026-11-30T00:00:00Z").lt("created_at", SWITCH).gte("received_at", "2026-11-27T00:00:00Z").order("id").range(a, b) as never);
  console.log("triage before (Opus, 30-Nov):", mix(before));
  console.log("triage after (Sonnet/Haiku):", mix(after));
  for (const r of after.filter((x) => x.relevance > 0).slice(-6)) console.log("   +", r.status.padEnd(9), r.subject.slice(0, 60), "|", (r.summary ?? "").slice(0, 90));
  for (const r of after.filter((x) => !(x.relevance > 0)).slice(-6)) console.log("   -", r.subject.slice(0, 60), "|", (r.summary ?? "").slice(0, 70));
  const { data: cc } = await db.from("completion_checks").select("status,created_at").gte("created_at", SWITCH);
  console.log("done-detection checks since switch:", JSON.stringify((cc ?? []).reduce<Record<string, number>>((a, r) => ({ ...a, [r.status]: (a[r.status] ?? 0) + 1 }), {})));
  const { data: pr } = await db.from("proposals").select("status,created_at").gte("created_at", SWITCH);
  console.log("proposals since switch:", pr?.length ?? 0);
  const { data: em } = await db.from("ai_usage").select("model,cost_usd").eq("job", "emailscan").gte("at", SWITCH);
  const byM = (em ?? []).reduce<Record<string, { n: number; c: number }>>((a, r) => { const k = r.model; a[k] = a[k] ?? { n: 0, c: 0 }; a[k].n++; a[k].c += Number(r.cost_usd); return a; }, {});
  for (const [m, v] of Object.entries(byM)) console.log("email triage on", m, v.n, "calls, avg US$", (v.c / v.n).toFixed(4));
}
main().catch((e) => { console.error(e); process.exit(1); });
