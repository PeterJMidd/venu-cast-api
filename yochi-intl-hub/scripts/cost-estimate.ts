// Read-only: per-call cost by job since the cheaper models went live, and how often agent runs happen.
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
const SWITCH = process.env.SINCE ?? "2026-11-30T21:06:00Z";
async function main() {
  const db = sbAdmin();
  const rows = await selectAll<{ at: string; job: string; model: string; cost_usd: number }>((a, b) => db.from("ai_usage").select("at,job,model,cost_usd").gte("at", SWITCH).order("id").range(a, b) as never);
  const by = new Map<string, { n: number; c: number; models: Set<string> }>();
  for (const r of rows) { const g = by.get(r.job) ?? { n: 0, c: 0, models: new Set<string>() }; g.n++; g.c += Number(r.cost_usd); g.models.add(r.model); by.set(r.job, g); }
  const hrs = (Date.now() - Date.parse(SWITCH)) / 3600_000;
  console.log(`since ${SWITCH} (${hrs.toFixed(1)} h): ${rows.length} calls, US$${rows.reduce((s, r) => s + Number(r.cost_usd), 0).toFixed(2)}`);
  for (const [j, g] of [...by].sort((a, b) => b[1].c - a[1].c)) console.log(`  ${j.padEnd(16)} ${String(g.n).padStart(4)} calls  US$${g.c.toFixed(3)}  avg US$${(g.c / g.n).toFixed(4)}  ${[...g.models].join(",")}`);
  const { data: runs } = await db.from("agent_runs").select("created_at,mode,batch_id,created_by,status").gte("created_at", new Date(Date.now() - 4 * 864e5).toISOString());
  const k = new Map<string, number>();
  for (const r of runs ?? []) { const key = `${r.created_at.slice(0, 10)} ${r.mode} ${r.batch_id ? "batch" : r.created_by ? "person" : "hub"}`; k.set(key, (k.get(key) ?? 0) + 1); }
  for (const [key, n] of [...k].sort()) console.log("  agent runs", key, n);
}
main().catch((e) => { console.error(e); process.exit(1); });
