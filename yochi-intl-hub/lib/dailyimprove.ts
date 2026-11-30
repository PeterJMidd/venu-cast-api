// The daily improvement cycle (server only; runs in the 07:30 job, the agents cron does the work).
//  1. refresh: open tasks where something has changed since their latest plan (a comment,
//     guidance note, linked email), that have no plan, whose plan is two weeks old, or that
//     are due within a week on a plan older than three days -> a new plan version that
//     builds on the last one and the team's guidance (max 20 a day, soonest due first)
//  2. progress: tasks due within 14 days whose plan has been stable for 2+ days and that
//     had no "Do it" in the last week -> "Do it" (drafts, research, filing; never sends)
//     (max 10 a day - OFF since 1-Dec-26: the cap is 0, see selectDaily)
// Learning compounds through what the agent already reads on every run: the team's guidance
// on this task and similar ones, lessons written up from finished tasks, and the playbooks.
import type { sbAdmin } from "./supabase/server";
import { BULK_NOTE } from "./agentqueue";
import { selectInAll } from "./pages";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const DAY = 86400_000;
export const REFRESH_NOTE = "DAILY REFRESH: improve the current plan with everything that has changed since it was written: new comments and updates on the task, the team's guidance, linked emails, new documents and filings, and what similar tasks taught us. Keep what still holds and anything the team edited. Start with a short section \"## What changed since the last plan\" (or \"Nothing material changed\"), then the full updated plan in the usual sections.";

type Act = { id: string; due_date: string | null; status: string; assignee_id: string | null };
const latest = (rows: { action_id: string; at: string }[] | null) => {
  const m = new Map<string, number>();
  for (const r of rows ?? []) m.set(r.action_id, Math.max(m.get(r.action_id) ?? 0, Date.parse(r.at)));
  return m;
};

// progress: 0 since 1-Dec-26 (Peter) - the automatic morning "Do it" runs are off: in their first days one finished and
// none of its email drafts was used. The "Do it" button on each task is unchanged; raise this cap to bring them back.
export async function selectDaily(db: Db, now = Date.now(), caps = { refresh: 20, progress: 0 }) {
  const { data: acts } = await selectAll((a, b) => db.from("actions").select("id,due_date,status,assignee_id").in("status", ["open", "in_progress", "waiting"]).order("id").range(a, b)).then((data) => ({ data }));
  const ids = (acts ?? []).map((a) => a.id);
  if (!ids.length) return { refresh: [] as string[], progress: [] as string[] };
  // split the ids (long .in() lists overflow the request) and page each part (emails on 150 tasks can pass 1,000 rows)
  const chunk = <T,>(f: (part: string[]) => { range: (a: number, b: number) => PromiseLike<{ data: T[] | null; error: { message: string } | null }> }) =>
    selectInAll<T>(ids, (part, a, b) => f(part).range(a, b));
  const [plans, comments, guidance, emails, runs] = await Promise.all([
    chunk<{ action_id: string; updated_at: string }>((p) => db.from("action_plans").select("action_id,updated_at").in("action_id", p).order("id")),
    chunk<{ action_id: string; created_at: string; author_text: string | null }>((p) => db.from("comments").select("action_id,created_at,author_text").in("action_id", p).gte("created_at", new Date(now - 60 * DAY).toISOString()).order("id")),
    chunk<{ action_id: string; updated_at: string }>((p) => db.from("action_guidance").select("action_id,updated_at").in("action_id", p).order("id")),
    chunk<{ action_id: string; received_at: string }>((p) => db.from("email_items").select("action_id,received_at").in("action_id", p).order("id")),
    chunk<{ action_id: string; mode: string; status: string; created_at: string }>((p) => db.from("agent_runs").select("action_id,mode,status,created_at").in("action_id", p).gte("created_at", new Date(now - 14 * DAY).toISOString()).order("id")),
  ]);
  const planAt = latest(plans.map((p) => ({ action_id: p.action_id, at: p.updated_at })));
  // the agent's own notes are not "new information"
  const activity = latest([
    ...comments.filter((c) => c.author_text !== "Hub agent").map((c) => ({ action_id: c.action_id, at: c.created_at })),
    ...guidance.map((g) => ({ action_id: g.action_id, at: g.updated_at })),
    ...emails.map((e) => ({ action_id: e.action_id, at: e.received_at })),
  ]);
  const busy = new Set(runs.filter((r) => ["queued", "running"].includes(r.status)).map((r) => r.action_id));
  const doneToday = new Set(runs.filter((r) => r.status === "done" && Date.parse(r.created_at) > now - DAY).map((r) => r.action_id));
  const executedWeek = new Set(runs.filter((r) => r.mode === "execute" && Date.parse(r.created_at) > now - 7 * DAY).map((r) => r.action_id));
  const due = (a: Act) => (a.due_date ? Date.parse(a.due_date) : Infinity);

  const refresh = (acts ?? []).filter((a) => !busy.has(a.id) && !doneToday.has(a.id)).map((a) => {
    const p = planAt.get(a.id);
    const act = activity.get(a.id) ?? 0;
    const why = !p ? "no plan" : act > p ? "new information" : now - p > 14 * DAY ? "plan two weeks old"
      : due(a) - now < 7 * DAY && now - p > 3 * DAY ? "due within a week" : null;
    return { a, why };
  }).filter((x) => x.why).sort((x, y) => (x.why === "new information" ? 0 : 1) - (y.why === "new information" ? 0 : 1) || due(x.a) - due(y.a))
    .slice(0, caps.refresh);
  const chosen = new Set(refresh.map((r) => r.a.id));
  const progress = (acts ?? []).filter((a) => a.status !== "waiting" && !busy.has(a.id) && !chosen.has(a.id) && !executedWeek.has(a.id)
    && due(a) - now < 14 * DAY && (planAt.get(a.id) ?? Infinity) < now - 2 * DAY)
    .sort((x, y) => due(x) - due(y)).slice(0, caps.progress);
  return { refresh: refresh.map((r) => r.a.id), reasons: Object.fromEntries(refresh.map((r) => [r.a.id, r.why])), progress: progress.map((a) => a.id) };
}

export async function runDailyImprovement(db: Db, systemUserId: string | null) {
  const sel = await selectDaily(db);
  const queue = async (ids: string[], mode: "propose" | "execute", question: string) => {
    if (!ids.length) return 0;
    const { data: batch } = await db.from("agent_batches").insert({ total: ids.length, mode, created_by: systemUserId }).select("id").single();
    await db.from("agent_runs").insert(ids.map((id) => ({ action_id: id, mode, status: "queued", question, created_by: systemUserId, batch_id: batch?.id ?? null })));
    return ids.length;
  };
  const refreshed = await queue(sel.refresh, "propose", REFRESH_NOTE);
  const progressed = await queue(sel.progress, "execute", `DAILY PROGRESS: this task is due soon. ${BULK_NOTE}`);
  return { refreshed, progressed };
}
