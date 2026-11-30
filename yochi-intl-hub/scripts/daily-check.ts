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
  // ---- added for intl-hub-51: the newer unattended work
  const { checkHealth } = await import("../lib/health");
  const { weekOnWeek } = await import("../lib/metrics");
  const { loadGrid, overBy } = await import("../lib/workload");
  const health = await checkHealth(db as never);
  const bad = health.filter((c) => c.status !== "ok");
  console.log(`== HEALTH: ${bad.length ? `${bad.length} to look at` : "everything running"}`);
  for (const c of bad) console.log(`  ${c.status === "fail" ? "PROBLEM" : "check"} ${c.area} / ${c.name}: ${c.detail}`);
  // the morning job's heavy work runs as queued steps: how long each took and what it did
  const { data: lastDay } = await db.from("daily_steps").select("run_date").order("run_date", { ascending: false }).limit(1).maybeSingle();
  if (lastDay) {
    const { data: steps } = await db.from("daily_steps").select("step,status,started_at,finished_at,error,stats").eq("run_date", lastDay.run_date).order("seq");
    console.log(`== MORNING STEPS ${lastDay.run_date}`);
    for (const st of steps ?? []) console.log(`  ${st.status.padEnd(8)} ${st.step.padEnd(14)} ${st.started_at && st.finished_at ? Math.round((Date.parse(st.finished_at) - Date.parse(st.started_at)) / 1000) + "s" : ""} ${st.error ? "ERROR " + st.error.slice(0, 150) : JSON.stringify(st.stats ?? {})}`);
  }

  // failed database calls recorded by the service-role client (lib/dberrors.ts) - the table, the call and the message
  const { data: dbe } = await db.from("db_errors").select("at,method,target,status,code,message,source,page").gte("at", new Date(Date.now() - 24 * 3600_000).toISOString()).limit(1000);
  const { summariseErrors, describe } = await import("../lib/dberrors");
  const dg = summariseErrors((dbe ?? []) as never).groups;
  console.log(`== DATABASE ERRORS (24 h): ${dg.length ? dg.length + " kinds" : "none"}`);
  for (const g of dg.slice(0, 15)) console.log(`  ${g.code ?? ""} ${describe(g)}`);

  // API spend by job (every Claude call is metered - lib/ai.ts)
  const { selectAll } = await import("../lib/pages");
  const { summariseSpend, usd } = await import("../lib/ai");
  const sp = summariseSpend(await selectAll((a, b) => db.from("ai_usage").select("at,job,model,input,output,cache_read,cache_write,cost_usd,status,error").gte("at", since).order("id").range(a, b) as never));
  console.log(`== AI SPEND since ${since.slice(0, 16)}: ${usd(sp.total)}, ${sp.calls} calls${sp.failed ? `, ${sp.failed} failed` : ""}${sp.limitAt ? ` - USAGE LIMIT HIT ${sp.limitAt}` : ""}`);
  for (const j of sp.jobs.slice(0, 12)) console.log(`  ${j.job.padEnd(16)} ${usd(j.cost).padStart(9)}  ${j.calls} calls, ${Math.round(j.input / 1000)}k in / ${Math.round(j.output / 1000)}k out  ${j.models.join(",")}`);

  const [{ data: risky }, { data: people }, { data: open }, { data: lr }, { data: ro }, { count: dirty }] = await Promise.all([
    db.from("actions").select("title,due_date,risk,risk_note,risk_next_step,risk_since,assignee_id").in("risk", ["at_risk", "late"]).not("status", "in", "(done,cancelled)").order("due_date").limit(300),
    db.from("profiles").select("id,full_name,weekly_capacity").eq("is_active", true),
    db.from("actions").select("assignee_id,due_date,risk").not("status", "in", "(done,cancelled)").limit(3000),
    db.from("learning_runs").select("started_at,summary,signals,error").order("started_at", { ascending: false }).limit(1),
    db.from("rec_outcomes").select("source,rec_confidence,agreed").gte("decided_at", new Date(Date.now() - 7 * 86400_000).toISOString()),
    db.from("actions").select("id", { count: "exact", head: true }).eq("sync_dirty", true),
  ]);
  const who = (id: string | null) => people?.find((p) => p.id === id)?.full_name ?? "UNASSIGNED";
  const fresh = (risky ?? []).filter((r) => r.risk_since && r.risk_since >= since);
  console.log(`== DELIVERY RISK: ${(risky ?? []).filter((r) => r.risk === "late").length} late, ${(risky ?? []).filter((r) => r.risk === "at_risk").length} at risk; newly flagged in 26h: ${fresh.length}; at risk with no owner: ${(risky ?? []).filter((r) => !r.assignee_id).length}`);
  for (const r of fresh.slice(0, 10)) console.log(`  NEW ${r.risk} ${r.due_date} ${r.title} (${who(r.assignee_id)})\n      why: ${String(r.risk_note).slice(0, 200)}\n      next: ${String(r.risk_next_step).slice(0, 160)}`);

  const grid = loadGrid((open ?? []) as never, new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" }));
  const over = (people ?? []).filter((p) => p.weekly_capacity != null && grid.get(p.id) && overBy(grid.get(p.id)!, p.weekly_capacity) > 0);
  console.log("== WORKLOAD over capacity (next 21 days):", over.map((p) => `${p.full_name} +${overBy(grid.get(p.id)!, p.weekly_capacity!)}`).join(", ") || "nobody");

  const wow = await weekOnWeek(db as never).catch(() => null);
  console.log("== WEEK ON WEEK", wow ? Object.entries(wow).map(([k, v]) => `${k} ${v.now} (${v.change >= 0 ? "+" : ""}${v.change})`).join("; ") : "not available yet (history started 29 Nov 2026)");

  const agreed = (ro ?? []).filter((r) => r.agreed).length;
  console.log(`== RECOMMENDATIONS (7 days): ${(ro ?? []).length ? `${agreed}/${(ro ?? []).length} decisions matched the Hub (${Math.round((100 * agreed) / (ro ?? []).length)}%); high confidence ${(ro ?? []).filter((r) => r.rec_confidence === "high" && r.agreed).length}/${(ro ?? []).filter((r) => r.rec_confidence === "high").length}` : "no decisions on recommended items yet"}`);
  console.log("== LEARNING last run", lr?.[0] ? `${lr[0].started_at.slice(0, 16)} ${lr[0].error ? `ERROR ${lr[0].error}` : String(lr[0].summary ?? "").slice(0, 240)}` : "none");
  console.log("== ASANA tasks waiting to push:", dirty ?? 0);
})();
