// Cancels every agent batch still in progress: queued runs are marked failed ("Paused to save API spend") so none start.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const { data: q } = await db.from("agent_runs").update({ status: "failed", error: "Paused to save API spend - run it again when needed", finished_at: new Date().toISOString() }).eq("status", "queued").select("id,batch_id");
  const batches = [...new Set((q ?? []).map((r) => r.batch_id).filter(Boolean))];
  if (batches.length) await db.from("agent_batches").update({ cancelled: true }).in("id", batches as string[]);
  const { count } = await db.from("agent_runs").select("*", { count: "exact", head: true }).eq("status", "running");
  console.log("cancelled queued runs:", q?.length, "batches:", batches.length, "still running (finish within minutes):", count);
}
main().catch((e) => { console.error(e); process.exit(1); });
