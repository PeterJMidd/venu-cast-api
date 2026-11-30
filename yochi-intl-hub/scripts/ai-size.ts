// Read-only: rough size of the prompts the frequent jobs send, and how often they run.
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
const tok = (chars: number) => Math.round(chars / 3.6);
async function main() {
  const db = sbAdmin();
  const open = await selectAll<{ id: string; title: string; market_id: string | null; due_date: string | null }>((a, b) => db.from("actions").select("id,title,market_id,due_date").not("status", "in", "(done,cancelled)").order("id").range(a, b) as never);
  const list = open.slice(0, 600).map((a) => `${a.id} | XX | ${a.title}`).join("\n");
  console.log("open tasks:", open.length, "| email triage action list ~", tok(list.length), "tokens per call");
  const { data: rules } = await db.from("learned_rules").select("rule").eq("status", "active");
  console.log("house rules:", rules?.length, "~", tok((rules ?? []).map((r) => r.rule).join("\n").length), "tokens");
  const since = new Date(Date.now() - 864e5).toISOString();
  const { data: files } = await db.from("email_drop_files").select("created_at,outcome").gte("created_at", since).limit(1000);
  const ai = (files ?? []).filter((f) => f.outcome !== "skipped");
  const runs = new Set(ai.map((f) => Math.floor(Date.parse(f.created_at) / 300000)));
  console.log("last 24h email files:", files?.length, "sent to AI:", ai.length, "≈ triage calls:", runs.size);
  const in21 = new Date(Date.now() + 21 * 864e5).toISOString().slice(0, 10);
  console.log("tasks due in next 21 days (risk-rated daily, 12 per call):", open.filter((a) => a.due_date && a.due_date <= in21).length);
  const { count: plans } = await db.from("agent_runs").select("*", { count: "exact", head: true }).gte("created_at", since);
  console.log("agent runs last 24h:", plans);
  const { data: hb } = await db.from("job_heartbeats").select("job,runs,failures,last_stats");
  for (const h of hb ?? []) console.log("hb", h.job, "runs", h.runs, "fails", h.failures, JSON.stringify(h.last_stats).slice(0, 160));
}
main().catch((e) => { console.error(e); process.exit(1); });
