// Pull urgent problems out of each market's latest finished compliance check.
import { createClient } from "@supabase/supabase-js";
import { extractUrgent, type ObFinding } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: runs } = await db.from("obligation_verifications").select("id,market_id,markets(code)").eq("status", "done").order("created_at", { ascending: false });
  const seen = new Set<string>();
  const latest = (runs ?? []).filter((r) => { const k = r.market_id ?? "GRP"; if (seen.has(k)) return false; seen.add(k); return true; });
  await Promise.all(latest.map(async (r) => {
    const n = await extractUrgent(db as never, r.id);
    const { data } = await db.from("obligation_verifications").select("findings").eq("id", r.id).single();
    const u = (data!.findings as ObFinding[]).filter((f) => f.kind === "urgent");
    console.log(`\n=== ${(r as any).markets?.code ?? "GRP"}: ${n} urgent`);
    for (const f of u) console.log(` [${f.official.severity}]${f.official.tracked ? " (tracked)" : ""} ${f.title}${f.official.next_due ? ` — by ${f.official.next_due}` : ""}`);
  }));
})();
