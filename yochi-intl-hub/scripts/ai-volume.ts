// Read-only: how many AI-backed things the Hub did per day over the last 7 days (to find what drives API spend).
import { sbAdmin } from "../lib/supabase/server";
const TABLES = ["agent_runs", "agent_batches", "source_reviews", "completion_checks", "obligation_verifications", "knowledge_jobs", "email_items", "risk_ratings", "hygiene_findings", "recommendations", "proposals", "job_heartbeats", "daily_steps"];
const TS = ["created_at", "at", "started_at", "checked_at", "reviewed_at", "rated_at", "ran_at"];
async function main() {
  const db = sbAdmin();
  const days = [...Array(7)].map((_, i) => new Date(Date.now() - (6 - i) * 864e5).toISOString().slice(0, 10));
  console.log("table".padEnd(26), days.map((d) => d.slice(5)).join("  "));
  for (const t of TABLES) {
    const { data, error } = await db.from(t).select("*").limit(1);
    if (error) { console.log(t, "-", error.message); continue; }
    const col = TS.find((c) => data?.[0] && c in data[0]);
    if (!col) { console.log(t, "no timestamp", Object.keys(data?.[0] ?? {}).join(",")); continue; }
    const n: number[] = [];
    for (const d of days) {
      const { count } = await db.from(t).select("*", { count: "exact", head: true }).gte(col, `${d}T00:00:00Z`).lt(col, `${d}T23:59:59.999Z`);
      n.push(count ?? 0);
    }
    console.log(`${t} (${col})`.padEnd(26), n.map((x) => String(x).padStart(5)).join(" "));
  }
  // email runs that actually called the AI (files > 0), per day
  for (const job of ["email", "agents", "steps"]) {
    const { data } = await db.from("job_heartbeats").select("*").eq("job", job).gte("at", `${days[0]}T00:00:00Z`).limit(1000);
    console.log(job, "heartbeats:", data?.length, "sample stats:", JSON.stringify(data?.[0]?.stats ?? data?.[0])?.slice(0, 300));
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
