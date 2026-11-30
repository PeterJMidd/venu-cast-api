// API spend by job from intl.ai_usage (every Claude call the Hub makes is metered - lib/ai.ts). HOURS=24 by default.
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
import { summariseSpend, usd, type UsageRow } from "../lib/ai";
async function main() {
  const db = sbAdmin();
  const since = new Date(Date.now() - Number(process.env.HOURS ?? 24) * 3600_000).toISOString();
  const rows = await selectAll<UsageRow>((a, b) => db.from("ai_usage").select("at,job,model,input,output,cache_read,cache_write,cost_usd,status,error").gte("at", since).order("id").range(a, b) as never);
  const sp = summariseSpend(rows);
  console.log(`since ${since}: ${usd(sp.total)} over ${sp.calls} calls, ${sp.failed} failed${sp.limitAt ? `, usage limit hit ${sp.limitAt}` : ""}`);
  for (const j of sp.jobs) console.log(`  ${j.job.padEnd(18)} ${usd(j.cost).padStart(9)}  ${String(j.calls).padStart(4)} calls  ${Math.round(j.input / 1000)}k in / ${Math.round(j.output / 1000)}k out  ${j.models.join(",")}`);
  const errs = rows.filter((r) => (r.status ?? 200) >= 400).slice(-3);
  for (const e of errs) console.log("  failed:", e.at, e.job, e.status, (e.error ?? "").slice(0, 140));
}
main().catch((e) => { console.error(e); process.exit(1); });
