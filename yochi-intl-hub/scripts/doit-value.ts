// Read-only: what the "Do it" (execute) runs have produced, and whether people used it.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const { data: runs } = await db.from("agent_runs").select("id,mode,status,created_at,batch_id,created_by,action_id,output").eq("mode", "execute").order("created_at");
  const done = (runs ?? []).filter((r) => r.status === "done");
  console.log("execute runs:", runs?.length, "done:", done.length, "first:", runs?.[0]?.created_at?.slice(0, 10));
  const ids = done.map((r) => r.id);
  const { data: drafts } = ids.length ? await db.from("email_drafts").select("run_id,status,created_at").in("run_id", ids) : { data: [] };
  const st = (drafts ?? []).reduce<Record<string, number>>((a, d) => ({ ...a, [d.status]: (a[d.status] ?? 0) + 1 }), {});
  console.log("email drafts from those runs:", drafts?.length, JSON.stringify(st));
  const acts = [...new Set(done.map((r) => r.action_id))];
  const { data: a } = acts.length ? await db.from("actions").select("id,status,title").in("id", acts) : { data: [] };
  const as = (a ?? []).reduce<Record<string, number>>((x, r) => ({ ...x, [r.status]: (x[r.status] ?? 0) + 1 }), {});
  console.log("their tasks now:", JSON.stringify(as));
  const { count: follow } = ids.length ? await db.from("actions").select("*", { count: "exact", head: true }).eq("source", "agent").gte("created_at", runs![0].created_at) : { count: 0 };
  console.log("follow-up tasks the agent created (source agent):", follow);
  for (const r of done.slice(-3)) console.log("\n--- sample output", r.created_at.slice(0, 16), "\n", String(r.output ?? "").slice(0, 900));
}
main().catch((e) => { console.error(e); process.exit(1); });
