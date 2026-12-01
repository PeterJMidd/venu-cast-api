// Queue one market's audit checklist for the agents cron. MARKET=SEA-MY (code) or "group".
import { queueAudit } from "../lib/auditchecklist";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const code = process.env.MARKET ?? "SEA-MY";
  const { data: m } = code === "group" ? { data: null } : await db.from("markets").select("id").eq("code", code).single();
  console.log(code, JSON.stringify(await queueAudit(db, m?.id ?? null, null)));
}
main().catch((e) => { console.error(e); process.exit(1); });
