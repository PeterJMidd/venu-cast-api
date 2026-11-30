// Bulk "Do it": queue an execute run for every open action, then work through
// the queue a few runs at a time (the cron worker and the request that queued
// them both call processQueue). Runs only prepare work - drafts are never sent.
import type { sbAdmin } from "./supabase/server";
import { runAgent } from "./agent";

type Db = ReturnType<typeof sbAdmin>;
export const PARALLEL = 2;   // two at a time (was four) so a batch spends slowly enough to stop
// a batch takes at most this many tasks (1-Dec-26: an uncapped "Run all" on ~38 tasks cost US$35 in an hour on Opus)
export const BATCH_MAX = 10;
const RECENT_DAYS = 7;

export const BULK_NOTE = "BULK RUN: you are working through every open action. Prepare everything you can now: research, find and attach the documents, and save email drafts for anything that needs to go to someone (drafts only - nothing is ever sent). Only create a follow-up action if genuinely new work is needed that this action does not cover. If the action needs a decision or information only a person has, say exactly what and from whom under \"Still needs a person\".";

export async function queueAll(db: Db, actionIds: string[], userId: string, mode: "execute" | "propose" = "execute") {
  const { data: open } = await db.from("actions").select("id").in("id", actionIds.slice(0, 500)).in("status", ["open", "in_progress", "waiting"]);
  const ids = (open ?? []).map((a) => a.id);
  const since = new Date(Date.now() - RECENT_DAYS * 86400_000).toISOString();
  const skip = new Set<string>();
  for (let i = 0; i < ids.length; i += 100) {
    const { data: recent } = await db.from("agent_runs").select("action_id")
      .in("action_id", ids.slice(i, i + 100)).or(`status.in.(queued,running),and(mode.eq.${mode},status.eq.done,created_at.gte.${since})`);
    for (const r of recent ?? []) skip.add(r.action_id);
  }
  const eligible = ids.filter((id) => !skip.has(id));
  const todo = eligible.slice(0, BATCH_MAX);
  const { data: batch } = await db.from("agent_batches").insert({ total: todo.length, mode, created_by: userId }).select("id").single();
  if (!batch) throw new Error("Could not create the batch");
  for (let i = 0; i < todo.length; i += 200) {
    await db.from("agent_runs").insert(todo.slice(i, i + 200).map((id) => ({
      action_id: id, mode, status: "queued", question: mode === "execute" ? BULK_NOTE : null, created_by: userId, batch_id: batch.id,
    })));
  }
  return { batch_id: batch.id, queued: todo.length, skipped: ids.length - eligible.length, over_cap: eligible.length - todo.length, not_open: actionIds.length - ids.length };
}

// claim up to n queued runs (oldest first) and run them in parallel
export async function processQueue(db: Db, n = PARALLEL) {
  // a run stuck in "running" for 20+ minutes was cut off; fail it so the batch can finish
  await db.from("agent_runs").update({ status: "failed", error: "Timed out", finished_at: new Date().toISOString() })
    .eq("status", "running").not("batch_id", "is", null).lt("created_at", new Date(Date.now() - 20 * 60_000).toISOString());
  const { count: running } = await db.from("agent_runs").select("id", { count: "exact", head: true }).eq("status", "running").not("batch_id", "is", null);
  const slots = Math.max(0, n - (running ?? 0));
  if (!slots) return 0;
  const { data: next } = await db.from("agent_runs").select("id").eq("status", "queued").order("created_at").limit(slots);
  const claimed: string[] = [];
  for (const r of next ?? []) {
    const { data: ok } = await db.from("agent_runs").update({ status: "running", created_at: new Date().toISOString() }).eq("id", r.id).eq("status", "queued").select("id");
    if (ok?.length) claimed.push(r.id);
  }
  await Promise.all(claimed.map((id) => runAgent(db, id)));
  return claimed.length;
}

export async function cancelBatch(db: Db, batchId: string) {
  await db.from("agent_batches").update({ cancelled: true }).eq("id", batchId);
  await db.from("agent_runs").update({ status: "failed", error: "Cancelled", finished_at: new Date().toISOString() }).eq("batch_id", batchId).eq("status", "queued");
}
