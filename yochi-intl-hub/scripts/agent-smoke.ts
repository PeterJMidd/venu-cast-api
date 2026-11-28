// One-off smoke test of the task agent against the live Hub database.
// Usage (env supplied by the caller): npx tsx scripts/agent-smoke.ts <action_id> <profile_id> [mode]
import { createClient } from "@supabase/supabase-js";
import { runAgent } from "../lib/agent";

async function main() {
  const [actionId, userId, mode = "propose", ...qParts] = process.argv.slice(2);
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, {
    db: { schema: "intl" }, auth: { persistSession: false },
  });
  const { data: run, error } = await db.from("agent_runs").insert({ action_id: actionId, mode, created_by: userId, question: qParts.join(" ") || null }).select("id").single();
  if (error) throw error;
  const t = Date.now();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  await runAgent(db as any, run.id);
  const { data } = await db.from("agent_runs").select("status,error,steps,sources,output").eq("id", run.id).single();
  console.log(JSON.stringify({ seconds: Math.round((Date.now() - t) / 1000), status: data?.status, error: data?.error,
    tools: (data?.steps as { tool: string }[]).map((s) => s.tool), sources: (data?.sources as unknown[]).length }, null, 1));
  console.log("----\n" + (data?.output ?? "").slice(0, 6000));
}
main().catch((e) => { console.error(e); process.exit(1); });
