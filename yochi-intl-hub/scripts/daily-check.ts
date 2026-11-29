// Morning check for the intl-hub-daily skill: what the Hub did in the last 24 hours and what needs a person.
// Read-only. Run: py scripts/run-live.py scripts/daily-check.ts
import { createClient } from "@supabase/supabase-js";
import { summariseDecisions } from "../lib/decisioncount";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
const since = new Date(Date.now() - 26 * 3600_000).toISOString();
(async () => {
  const [{ data: jobs }, { data: runs }, { data: plans }, { data: drafts }, { data: reviews }, { data: srcFail }, { data: mail }, { data: lastDrop }, { data: srcRun }] = await Promise.all([
    db.from("sync_log").select("job,started_at,finished_at,ok,stats,error").gte("started_at", since).order("started_at", { ascending: false }).limit(60),
    db.from("agent_runs").select("mode,status,error").gte("created_at", since),
    db.from("action_plans").select("action_id,body,source,updated_at,actions(title,due_date,assignee_id)").eq("source", "agent").gte("updated_at", since).order("updated_at", { ascending: false }).limit(25),
    db.from("email_drafts").select("id").gte("created_at", since),
    db.from("source_reviews").select("file_name,findings").gte("created_at", since),
    db.from("source_files").select("path,error").eq("review_status", "failed").limit(10),
    db.from("email_items").select("mailbox,received_at,relevance").gte("received_at", since),
    db.from("email_drop_files").select("created_at,outcome").order("created_at", { ascending: false }).limit(1),
    db.from("source_runs").select("started_at,files,new_files,changed,error").order("started_at", { ascending: false }).limit(1),
  ]);
  const count = <T,>(rows: T[] | null, key: (r: T) => string) => (rows ?? []).reduce<Record<string, number>>((a, r) => { const k = key(r); a[k] = (a[k] ?? 0) + 1; return a; }, {});
  const dec = await summariseDecisions(db as never);
  console.log("== JOBS (last 26h)");
  // the daily job in full; routine jobs (Asana, email, notify, agents) only as counts, plus any errors
  for (const j of jobs ?? []) if (j.job === "daily" || j.error) console.log(` ${j.job} ${j.started_at.slice(0, 16)} ${j.error ? `ERROR ${String(j.error).slice(0, 160)}` : JSON.stringify(j.stats ?? {}).slice(0, 400)}`);
  console.log(" routine runs:", JSON.stringify(count((jobs ?? []).filter((j) => j.job !== "daily"), (j) => j.job)));
  console.log("== AGENT RUNS", JSON.stringify(count(runs, (r) => `${r.mode}:${r.status}`)));
  for (const r of (runs ?? []).filter((x) => x.status === "failed").slice(0, 5)) console.log(`  failed ${r.mode}: ${String(r.error).slice(0, 160)}`);
  console.log(`== PLANS REFRESHED BY THE AGENT: ${(plans ?? []).length}; EMAIL DRAFTS PREPARED: ${(drafts ?? []).length}`);
  for (const p of plans ?? []) {
    const a = p.actions as unknown as { title: string; due_date: string | null } | null;
    const changed = /## What changed[^\n]*\n([\s\S]*?)(\n## |$)/.exec(p.body)?.[1]?.trim().slice(0, 300) ?? "(no change note)";
    console.log(`--- action ${p.action_id} | ${a?.title} | due ${a?.due_date ?? "-"}\n    changed: ${changed.replace(/\n/g, " ")}\n    has owner/dates/drafts sections: ${/## Delegation/.test(p.body) ? "delegation" : "NO DELEGATION"}, ${/\b20\d\d-\d\d-\d\d|\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/.test(p.body) ? "dates" : "NO DATES"}, ${p.body.length} chars`);
  }
  console.log("== DOCUMENTS READ:", (reviews ?? []).length, "with", (reviews ?? []).reduce((a, r) => a + ((r.findings ?? []) as unknown[]).length, 0), "proposed updates; failed reads:", (srcFail ?? []).length);
  for (const f of srcFail ?? []) console.log(`  could not read ${f.path}: ${String(f.error).slice(0, 120)}`);
  console.log("== SHAREPOINT INVENTORY", JSON.stringify(srcRun?.[0] ?? {}));
  console.log("== EMAIL FEED: last drop file", lastDrop?.[0]?.created_at ?? "none", "| emails in last 26h", JSON.stringify(count(mail, (m) => `${m.mailbox}${m.relevance ? ":relevant" : ""}`)));
  console.log("== DECISIONS WAITING", dec.total, JSON.stringify(dec.groups));
  for (const u of dec.urgent.filter((x) => x.severity === "critical").slice(0, 10)) console.log(`  CRITICAL ${u.title}${u.act_by ? ` (act by ${u.act_by})` : ""}`);
})();
