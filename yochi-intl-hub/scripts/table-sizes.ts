// Row counts for every intl table (to find tables a plain select would cut off at 1,000 rows).
import { sbAdmin } from "../lib/supabase/server";

const TABLES = ["action_guidance", "action_plans", "actions", "agent_batches", "agent_runs", "asana_projects", "asana_users", "audit_log", "briefings", "calendar_feeds", "checklist_items", "checklist_templates", "comments", "completion_checks", "compliance_searches", "contact_markets", "contact_merges", "contacts", "daily_metrics", "daily_steps", "document_links", "documents", "email_drafts", "email_drop_files", "email_items", "events", "fee_checks", "fee_invoices", "fee_schedule", "fee_terms", "fee_verifications", "firm_suggestions", "firms", "hygiene_findings", "issues", "job_heartbeats", "knowledge", "knowledge_jobs", "knowledge_versions", "late_payment_terms", "learned_rules", "learning_runs", "market_access", "market_reviews", "markets", "minimum_checks", "notify_outbox", "obligation_verifications", "obligations", "pnl_packs", "profiles", "proposals", "questions", "rec_outcomes", "recharge_accounts", "recharge_invoices", "recharge_lines", "recharge_summary", "routines", "royalty_lines", "source_files", "source_reviews", "source_runs", "stores", "streams", "sync_log", "template_items", "waits", "wht_items", "wht_searches", "xero_name_suggestions"];

async function main() {
  const db = sbAdmin();
  for (const t of TABLES) {
    const { count, error } = await db.from(t).select("*", { count: "exact", head: true });
    if (error || (count ?? 0) > 500) console.log(t.padEnd(24), error ? `ERR ${error.message}` : count);
  }
}
main();
