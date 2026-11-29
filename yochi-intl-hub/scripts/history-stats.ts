// What the six-month email history import captured (emails received more than 3 days before the Hub saw them,
// added in the last 6 hours). Read-only. Run: py scripts/run-live.py scripts/history-stats.ts
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const since = new Date(Date.now() - Number(process.env.HOURS ?? 6) * 3600_000).toISOString();
  const old = new Date(Date.now() - 3 * 86400_000).toISOString();
  const [{ data: items }, { data: props }, { data: contacts }, { data: markets }, { data: mk }, { data: drops }] = await Promise.all([
    db.from("email_items").select("received_at,relevance,status,market_id,action_id,from_address,subject,summary").gte("created_at", since).lt("received_at", old),
    db.from("proposals").select("title,priority,reason,market_id").like("reason", "From email history%"),
    db.from("contacts").select("full_name,email,organisation").eq("approved", false).like("notes", "Suggested from email%").gte("created_at", since),
    db.from("markets").select("name,summary").eq("confirmed", false).gte("created_at", since),
    db.from("markets").select("id,name"),
    db.from("email_drop_files").select("outcome").like("file_name", "hist-%"),
  ]);
  const name = (id: string | null) => mk?.find((m) => m.id === id)?.name ?? "Group / none";
  const rel = (items ?? []).filter((i) => i.relevance);
  const byMonth: Record<string, number> = {}; for (const i of items ?? []) { const k = String(i.received_at).slice(0, 7); byMonth[k] = (byMonth[k] ?? 0) + 1; }
  const byMarket: Record<string, number> = {}; for (const i of rel) { const k = name(i.market_id); byMarket[k] = (byMarket[k] ?? 0) + 1; }
  const outcomes: Record<string, number> = {}; for (const d of drops ?? []) outcomes[d.outcome] = (outcomes[d.outcome] ?? 0) + 1;
  console.log(JSON.stringify({ history_files_processed: outcomes, emails_added: items?.length, relevant: rel.length, linked_to_tasks: rel.filter((i) => i.action_id).length,
    proposals_from_history: props?.length, contacts_suggested: contacts?.length, markets_spotted: markets?.length, by_month: byMonth, relevant_by_market: byMarket }, null, 1));
  console.log("\nPROPOSALS (work that still looks outstanding):"); for (const p of props ?? []) console.log(` - [${p.priority}] ${name(p.market_id)}: ${p.title}`);
  console.log("\nCONTACTS:"); for (const c of contacts ?? []) console.log(` - ${c.full_name} <${c.email}> ${c.organisation ?? ""}`);
  console.log("\nMARKETS SPOTTED:"); for (const m of markets ?? []) console.log(` - ${m.name}: ${String(m.summary).slice(0, 140)}`);
})();
