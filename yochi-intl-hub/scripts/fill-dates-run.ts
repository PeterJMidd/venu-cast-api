// Tidy labels and find missing dates on every market's latest compliance check, then report.
import { createClient } from "@supabase/supabase-js";
import { fillDates, type ObFinding } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: runs } = await db.from("obligation_verifications").select("id,market_id,markets(code)").eq("status", "done").order("created_at", { ascending: false });
  const seen = new Set<string>();
  const latest = (runs ?? []).filter((r) => { const k = r.market_id ?? "GRP"; if (seen.has(k)) return false; seen.add(k); return true; });
  await Promise.all(latest.map(async (r) => {
    try {
      const res = await fillDates(db as never, r.id);
      const { data } = await db.from("obligation_verifications").select("findings").eq("id", r.id).single();
      const left = (data!.findings as ObFinding[]).filter((f) => !f.decision && ["new", "uncertain"].includes(f.kind) && (!f.official.next_due || !f.official.frequency));
      console.log(`${(r as any).markets?.code ?? "GRP"}: ${JSON.stringify(res)}; still undated: ${left.map((f) => f.title).join("; ") || "none"}`);
    } catch (e) { console.log(`${(r as any).markets?.code ?? "GRP"}: FAILED ${e instanceof Error ? e.message : e}`); }
  }));
})();
