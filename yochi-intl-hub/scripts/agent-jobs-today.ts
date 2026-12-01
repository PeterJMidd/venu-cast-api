// Which "agent"-job work ran today (Melbourne): playbooks, questions, compliance-date checks, daily steps.
import { sbAdmin } from "../lib/supabase/server";
const t = (at: string | null) => (at ? new Date(at).toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "2-digit", minute: "2-digit", hour12: false }) : "-");
async function main() {
  const db = sbAdmin();
  const day = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const since = new Date(`${day}T00:00:00+11:00`).toISOString();
  for (const [tbl, col] of [["knowledge_jobs", "finished_at"], ["questions", "answered_at"], ["obligation_verifications", "finished_at"], ["agent_runs", "finished_at"]] as const) {
    const { data, error } = await db.from(tbl).select("*").gte(col, since).order(col);
    if (error) { console.log(tbl, "ERR", error.message); continue; }
    console.log(`== ${tbl}: ${data?.length}`);
    for (const r of data ?? []) console.log(" ", t(r[col]), r.status, r.kind ?? r.mode ?? "", String(r.topic ?? r.question ?? r.market_id ?? r.action_id ?? "").slice(0, 60), r.batch_id ? "batch" : "", r.error ? String(r.error).slice(0, 50) : "");
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
