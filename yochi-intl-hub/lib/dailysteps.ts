// The morning job's heavy work, run as a queue of steps (server only). The morning job (07:30 Melbourne) does the quick,
// time-critical work and the digests, then planDay() queues today's steps; /api/cron/steps (every 5 min) runs them in
// order with runSteps(), one request per batch so no single request passes the 800-second limit. Each step records its
// result, a step cut off by the time limit is retried once, and Health shows any that failed or did not finish.
import type { sbAdmin } from "./supabase/server";
import { runAgent } from "./agent";
import { refreshFirms } from "./firms";
import { findDuplicates } from "./contacttidy";
import { suggestFirms } from "./firmsuggest";
import { suggestXeroNames } from "./xeromatch";
import { findPartnerContacts } from "./partnercontacts";
import { inventorySources } from "./sourcesync";
import { queueRefreshes } from "./knowledgegen";
import { runDailyImprovement } from "./dailyimprove";
import { runLearning } from "./learning";
import { chaseWaits } from "./waits";
import { expireDrafts } from "./outbox";
import { findTidyUps } from "./hygiene";
import { proposeOwners, proposeRebalance } from "./workload";
import { foldFindings } from "./docfold";
import { recommendChecks, recommendContacts, recommendFindings } from "./recommend";
import { mergeProposals } from "./proposalmerge";
import { triageProposals } from "./proposaltriage";
import { buildPack } from "./pnl";
import { generateBriefing, mondayOf } from "./briefing";
import { buildGroupReview, buildMarketReview, reviewableMarkets } from "./review";

import { melbDay, stepsFor } from "./stepsplan";
export { DAILY, dayStatus, melbDay, stepLabel, stepsFor, type StepRow } from "./stepsplan";

type Db = ReturnType<typeof sbAdmin>;
type Stats = Record<string, unknown>;
const MIN = 60_000;
export const STALE_MIN = 15;          // a step "running" this long was cut off by the time limit (800 s)
const START_BUDGET_MS = 4 * MIN;      // a batch starts no new step after this, so it finishes inside the limit

const lastMonth = (day: string) => { const d = new Date(`${day}T00:00:00Z`); return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() - 1, 1)).toISOString().slice(0, 7); };

// queue today's steps (idempotent: a re-run of the morning job adds nothing); yesterday's unfinished steps are skipped,
// not carried over - today's run does the same work on fresher data
export async function planDay(db: Db, day = melbDay()) {
  await db.from("daily_steps").update({ status: "skipped", finished_at: new Date().toISOString(), error: "Not reached before the next morning run" })
    .eq("status", "pending").lt("run_date", day);
  const [{ data: packs }, reviews] = await Promise.all([
    db.from("markets").select("id").not("sales_source", "is", null),
    reviewableMarkets(db).catch(() => [] as { id: string }[]),
  ]);
  const rows = stepsFor(day, (packs ?? []).map((m) => m.id), reviews.map((m) => m.id)).map((s) => ({ ...s, run_date: day }));
  const { error } = await db.from("daily_steps").upsert(rows, { onConflict: "run_date,step", ignoreDuplicates: true });
  if (error) throw new Error(error.message);
  return rows.length;
}

async function adminId(db: Db) {
  const { data } = await db.from("profiles").select("id").eq("role", "admin").eq("is_active", true).order("created_at").limit(1).maybeSingle();
  return data?.id ?? null;
}

// what each step does
async function runStep(db: Db, step: string, day: string): Promise<Stats> {
  const [kind, arg] = step.split(":");
  switch (kind) {
    case "inventory": { const r = await inventorySources(db); return { files: r.files, added: r.added, changed: r.changed, removed: r.removed }; }
    case "firms": {
      await refreshFirms(db);
      const merges = await findDuplicates(db);
      const xero = (await suggestXeroNames(db)).proposed;
      const firms = (await suggestFirms(db)).proposed;
      await findPartnerContacts(db);
      return { contact_merges_proposed: merges, xero_names_suggested: xero, firms_suggested: firms };
    }
    case "learning": return { rules_learned: (await runLearning(db)).new_rules };
    case "tidy": {   // three separate AI checks: one failing doesn't stop the other two (the step still fails, naming it)
      const out: Stats = {}, errs: string[] = [];
      const part = async (name: string, label: string, f: () => Promise<{ proposed: number }>) => {
        try { out[name] = (await f()).proposed; } catch (e) { errs.push(`${label}: ${e instanceof Error ? e.message : String(e)}`); }
      };
      await part("tidy_ups", "Task tidy-ups", () => findTidyUps(db));
      await part("workload_moves", "Workload moves", () => proposeRebalance(db));
      await part("owners_proposed", "Owners", () => proposeOwners(db));
      if (errs.length) throw new Error(`${errs.join(" | ")} (done: ${JSON.stringify(out)})`);
      return out;
    }
    case "proposals": { const pm = await mergeProposals(db); return { folded: pm.into_proposal + pm.into_task, resolved_flagged: (await triageProposals(db, { limit: 60 })).resolved }; }
    case "docfold": { const df = await foldFindings(db); return { folded: df.into_finding + df.into_hub }; }
    case "recommend": return { findings: (await recommendFindings(db, { limit: 200 })).checked, contacts: (await recommendContacts(db)).checked, checks: (await recommendChecks(db)).checked };
    case "chases": { const expired = await expireDrafts(db); const ch = await chaseWaits(db); return { drafts_expired: expired, chase_drafts: ch.drafts, waits_escalated: ch.escalated }; }
    case "routines": return { routines: await runRoutines(db, day) };
    case "lessons": return { lessons: await runLessons(db), rechecks: await queueRefreshes(db, { max: 1 }) };
    case "improvement": { const di = await runDailyImprovement(db, await adminId(db)); return { plans_refreshed: di.refreshed, tasks_progressed: di.progressed }; }
    case "pack": { await buildPack(db, arg, lastMonth(day), null, true); return { period: lastMonth(day) }; }
    case "review": { if (arg === "group") await buildGroupReview(db, lastMonth(day), null); else await buildMarketReview(db, arg, lastMonth(day), null); return { period: lastMonth(day) }; }
    case "briefing": { await generateBriefing(db, mondayOf(new Date(`${day}T12:00:00Z`))); return { week: mondayOf(new Date(`${day}T12:00:00Z`)) }; }
    default: throw new Error(`Unknown step ${step}`);
  }
}

// routines that are due (max 6 a day; each posts its result as an update)
async function runRoutines(db: Db, day: string) {
  const { data: due } = await db.from("routines").select("*").eq("is_active", true).lte("next_run_on", day).limit(6);
  let n = 0;
  for (const r of due ?? []) {
    const { data: run } = await db.from("agent_runs").insert({ action_id: r.action_id, mode: "routine", question: r.instruction, created_by: r.created_by }).select("id").single();
    if (!run) continue;
    await runAgent(db, run.id);
    const { data: done } = await db.from("agent_runs").select("output,status").eq("id", run.id).single();
    if (done?.status === "done" && done.output) await db.from("comments").insert({ action_id: r.action_id, author_text: `Routine: ${r.name}`, body: done.output });
    const next = new Date(`${day}T00:00:00Z`);
    if (r.cadence === "daily") next.setUTCDate(next.getUTCDate() + 1);
    else if (r.cadence === "weekly") next.setUTCDate(next.getUTCDate() + 7);
    else if (r.cadence === "monthly") next.setUTCMonth(next.getUTCMonth() + 1);
    else next.setUTCMonth(next.getUTCMonth() + 3);
    await db.from("routines").update({ last_run_at: new Date().toISOString(), next_run_on: next.toISOString().slice(0, 10) }).eq("id", r.id);
    n++;
  }
  return n;
}

// self-updating playbooks: tasks finished in the last 3 days with real work behind them are written up (max 4 a day)
async function runLessons(db: Db) {
  const since = new Date(Date.now() - 3 * 24 * 60 * MIN).toISOString();
  const { data: closed } = await db.from("actions").select("id,created_by,assignee_id").eq("status", "done").is("learned_at", null).gte("completed_at", since).limit(20);
  let lessons = 0;
  for (const a of closed ?? []) {
    if (lessons >= 4) break;
    const [{ count: nComments }, { count: nRuns }] = await Promise.all([
      db.from("comments").select("id", { count: "exact", head: true }).eq("action_id", a.id),
      db.from("agent_runs").select("id", { count: "exact", head: true }).eq("action_id", a.id).eq("status", "done"),
    ]);
    await db.from("actions").update({ learned_at: new Date().toISOString() }).eq("id", a.id);
    if (!nComments && !nRuns) continue;
    const { data: run } = await db.from("agent_runs").insert({ action_id: a.id, mode: "lesson", created_by: a.assignee_id ?? a.created_by }).select("id").single();
    if (run) { await runAgent(db, run.id); lessons++; }
  }
  return lessons;
}

// work through pending steps in order. One runner at a time: if a step is running (and not stale) this batch does
// nothing. A stale step was cut off by the time limit: retried once, then marked failed.
export async function runSteps(db: Db, opts: { budgetMs?: number } = {}) {
  const t0 = Date.now();
  const budget = opts.budgetMs ?? START_BUDGET_MS;
  const stale = new Date(t0 - STALE_MIN * MIN).toISOString();
  const now = () => new Date().toISOString();
  await db.from("daily_steps").update({ status: "failed", finished_at: now(), error: "Cut off by the time limit twice" }).eq("status", "running").lt("started_at", stale).gte("attempts", 2);
  await db.from("daily_steps").update({ status: "pending" }).eq("status", "running").lt("started_at", stale).lt("attempts", 2);
  const { count: busy } = await db.from("daily_steps").select("id", { count: "exact", head: true }).eq("status", "running");
  const ran: { step: string; ok: boolean; seconds: number; error?: string }[] = [];
  if (busy) return { ran, busy: true };
  const since = new Date(t0 - 2 * 24 * 60 * MIN).toISOString().slice(0, 10);
  while (Date.now() - t0 < budget) {
    const { data: next } = await db.from("daily_steps").select("id,step,run_date,attempts").eq("status", "pending").gte("run_date", since)
      .order("run_date").order("seq").limit(1).maybeSingle();
    if (!next) break;
    const { data: claimed } = await db.from("daily_steps").update({ status: "running", started_at: now(), attempts: next.attempts + 1, error: null })
      .eq("id", next.id).eq("status", "pending").select("id").maybeSingle();
    if (!claimed) break;   // another runner took it
    const s0 = Date.now();
    try {
      const stats = await runStep(db, next.step, next.run_date);
      await db.from("daily_steps").update({ status: "done", finished_at: now(), stats: stats as never }).eq("id", next.id);
      ran.push({ step: next.step, ok: true, seconds: Math.round((Date.now() - s0) / 1000) });
    } catch (e) {
      const msg = (e instanceof Error ? e.message : String(e)).slice(0, 1000);
      await db.from("daily_steps").update({ status: "failed", finished_at: now(), error: msg }).eq("id", next.id);
      ran.push({ step: next.step, ok: false, seconds: Math.round((Date.now() - s0) / 1000), error: msg });
    }
  }
  return { ran, busy: false };
}

