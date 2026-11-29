// Row counts for every intl table (to find tables a plain select would cut off at 1,000 rows).
import { sbAdmin } from "../lib/supabase/server";

const TABLES = ["actions", "action_comments", "action_guidance", "audit_log", "email_items", "email_drafts", "events", "proposals", "source_files",
  "source_reviews", "source_runs", "contacts", "firms", "notify_outbox", "agent_runs", "hygiene_suggestions", "completion_checks", "rec_outcomes",
  "finding_outcomes", "learned_rules", "daily_metrics", "job_heartbeats", "knowledge", "issues", "obligations", "markets", "profiles", "market_access",
  "xero_name_suggestions", "firm_suggestions", "contact_merges", "calendar_feeds", "fee_checks", "waits", "uploads", "filings", "wht_items"];

async function main() {
  const db = sbAdmin();
  for (const t of TABLES) {
    const { count, error } = await db.from(t).select("*", { count: "exact", head: true });
    console.log(t.padEnd(24), error ? `ERR ${error.message}` : count);
  }
}
main();
