import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const since = new Date(Date.now() - 3 * 3600_000).toISOString();
  const { data } = await db.from("agent_runs").select("id,mode,status,created_at,finished_at,batch_id,created_by,error,action_id").gte("created_at", since).order("created_at");
  for (const r of data ?? []) console.log(r.created_at.slice(11, 19), r.mode, r.status, r.batch_id ? "batch" : "", r.created_by ? "by person" : "by Hub", (r.error ?? "").slice(0, 60));
  const { count: q } = await db.from("agent_runs").select("*", { count: "exact", head: true }).eq("status", "queued");
  console.log("queued now:", q);
  const { data: b } = await db.from("agent_batches").select("*").order("created_at", { ascending: false }).limit(3);
  console.log(JSON.stringify(b));
  const { data: ks } = await db.from("knowledge_jobs").select("status,created_at").gte("created_at", since);
  console.log("knowledge jobs:", JSON.stringify(ks));
  const { data: ds } = await db.from("daily_steps").select("step,status,started_at,finished_at").eq("run_date", new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" }));
  console.log("steps:", JSON.stringify(ds));
}
main().catch((e) => { console.error(e); process.exit(1); });
