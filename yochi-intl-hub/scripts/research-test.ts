// Live check of the research agent on its research model (Haiku): one small SharePoint look-up, nothing written.
import { agentLoop } from "../lib/agent";
import { modelFor } from "../lib/ai";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const { data: m } = await db.from("markets").select("id,code").eq("code", "SG").single();
  const steps: { tool: string; input: unknown }[] = [];
  const t0 = new Date().toISOString();
  const out = await agentLoop("Find the executed Singapore master franchise or licence agreement in SharePoint. Reply with its file name and the date it was signed, in two lines. Nothing else.",
    "ask", { run: null, action: null, visibleMarkets: [m!.id], isAdmin: true, marketCode: "SG", sources: [] }, steps, db as never, { model: modelFor("research"), job: "research" });
  console.log("model:", modelFor("research"), "| steps:", steps.map((s) => s.tool).join(", "));
  console.log("answer:", out.slice(0, 400));
  await new Promise((r) => setTimeout(r, 2000));
  const { data } = await db.from("ai_usage").select("model,input,cache_read,output,cost_usd").eq("job", "research").gte("at", t0);
  console.log("metered:", (data ?? []).length, "calls, US$", (data ?? []).reduce((s, r) => s + Number(r.cost_usd), 0).toFixed(4), JSON.stringify(data?.map((r) => r.model)));
  await db.from("ai_usage").delete().eq("job", "research").gte("at", t0);
}
main().catch((e) => { console.error(e); process.exit(1); });
