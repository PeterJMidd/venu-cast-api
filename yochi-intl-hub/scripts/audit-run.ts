// Draft (or refresh) one market's audit checklist now, without waiting for the agents cron. MARKET=SG (code) or "group".
import { queueAudit, researchAudit } from "../lib/auditchecklist";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const code = process.env.MARKET ?? "SG";
  const { data: m } = code === "group" ? { data: null } : await db.from("markets").select("id").eq("code", code).single();
  const t0 = new Date().toISOString();
  const q = await queueAudit(db, m?.id ?? null, null);
  console.log("run", q.run_id, q.queued ? "queued" : "already queued/running");
  const r = await researchAudit(db, q.run_id!);
  const { data: run } = await db.from("audit_runs").select("status,added,updated,error").eq("id", q.run_id!).single();
  console.log("result", JSON.stringify(r), JSON.stringify(run));
  let iq = db.from("audit_items").select("area,title,applies,owed_by,period,due_date,evidence,suggested_name,confidence");
  iq = m ? iq.eq("market_id", m.id) : iq.is("market_id", null);
  const { data: items } = await iq.order("area").order("sort");
  for (const i of items ?? []) console.log(`${i.area.padEnd(11)} ${i.applies.padEnd(9)} ${i.owed_by.padEnd(7)} ${String(i.period ?? "").padEnd(14)} ${i.due_date ?? "          "} ${i.title.slice(0, 70)}${i.suggested_name ? `  [file: ${i.suggested_name.split("/").pop()?.slice(0, 40)}]` : ""}`);
  await new Promise((res) => setTimeout(res, 2000));
  const { data: u } = await db.from("ai_usage").select("job,model,cost_usd").gte("at", t0);
  const by = (u ?? []).reduce<Record<string, number>>((a, x) => ({ ...a, [`${x.job} ${x.model}`]: (a[`${x.job} ${x.model}`] ?? 0) + Number(x.cost_usd) }), {});
  console.log("cost:", JSON.stringify(by), "total US$", (u ?? []).reduce((s, x) => s + Number(x.cost_usd), 0).toFixed(3));
}
main().catch((e) => { console.error(e); process.exit(1); });
