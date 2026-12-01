// Audit checklist queue and item counts per market.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const { data: mk } = await db.from("markets").select("id,code");
  const code = (id: string | null) => (id ? mk?.find((m) => m.id === id)?.code ?? id : "GROUP");
  const { data: runs } = await db.from("audit_runs").select("market_id,status,added,updated,error,created_at").order("created_at");
  for (const r of runs ?? []) console.log(code(r.market_id).padEnd(7), r.status.padEnd(9), `+${r.added ?? 0} ~${r.updated ?? 0}`, r.error ? String(r.error).slice(0, 80) : "");
  const { data: items } = await db.from("audit_items").select("market_id,applies");
  const by: Record<string, number> = {};
  for (const i of items ?? []) by[code(i.market_id)] = (by[code(i.market_id)] ?? 0) + 1;
  console.log("items:", JSON.stringify(by));
  const t = new Date(); t.setUTCHours(0, 0, 0, 0);
  const { data: u } = await db.from("ai_usage").select("job,cost_usd").in("job", ["research", "auditchecklist", "auditmatch"]).gte("at", new Date(Date.now() - 6 * 3600e3).toISOString());
  console.log("audit-related spend last 6h US$", (u ?? []).reduce((s, x) => s + Number(x.cost_usd), 0).toFixed(2));
}
main().catch((e) => { console.error(e); process.exit(1); });
