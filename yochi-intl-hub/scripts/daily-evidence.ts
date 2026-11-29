// Did the morning job finish? Heartbeats plus the timestamps its later steps leave behind.
import { sbAdmin } from "../lib/supabase/server";

async function main() {
  const db = sbAdmin();
  console.log("heartbeats", JSON.stringify((await db.from("job_heartbeats").select("*")).data, null, 1));
  const last = async (t: string, col: string, f?: (q: any) => any) => {
    let q = db.from(t).select(col).not(col, "is", null).order(col, { ascending: false }).limit(3);
    if (f) q = f(q);
    const { data, error } = await q;
    console.log(t.padEnd(18), col.padEnd(14), error ? error.message : (data ?? []).map((r: any) => r[col]).join(" | "));
  };
  await last("proposals", "triaged_at");
  await last("learned_rules", "created_at");
  await last("hygiene_suggestions", "created_at");
  await last("email_drafts", "created_at");
  await last("daily_metrics", "taken_at");
  await last("firm_suggestions", "created_at");
  await last("contact_merges", "created_at");
  await last("xero_name_suggestions", "created_at");
  await last("fee_checks", "created_at");
  await last("source_runs", "started_at");
}
main();
