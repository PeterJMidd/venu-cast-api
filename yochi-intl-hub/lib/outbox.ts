// Outbox housekeeping (server only): drafts that can no longer be useful expire - the task closed, the wait it
// chased ended, or it sat unused for 30 days. Expiry is not a discard (the learning loop ignores it).
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
// live = draft ids that an open wait still points at
export function isExpired(d: { id: string; kind: string; created_at: string; task_status: string | null }, live: Set<string | null>, olderThan: string) {
  return d.task_status === "done" || d.task_status === "cancelled" || (d.kind === "chase" && !live.has(d.id)) || d.created_at < olderThan;
}
export async function expireDrafts(db: Db) {
  const { data: open } = await selectAll((a, b) => db.from("email_drafts").select("id,kind,created_at,actions(status)").eq("status", "draft").order("id").range(a, b)).then((data) => ({ data }));
  const { data: waits } = await db.from("waits").select("last_draft_id").neq("status", "resolved").not("last_draft_id", "is", null);
  const live = new Set((waits ?? []).map((w) => w.last_draft_id));
  const old = new Date(Date.now() - 30 * 86400_000).toISOString();
  const ids = (open ?? []).filter((d) => isExpired({ ...d, task_status: (d.actions as unknown as { status: string } | null)?.status ?? null }, live, old)).map((d) => d.id);
  for (let i = 0; i < ids.length; i += 150) await db.from("email_drafts").update({ status: "expired" }).in("id", ids.slice(i, i + 150));
  return ids.length;
}
