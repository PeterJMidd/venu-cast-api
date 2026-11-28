// Wait (up to 45 min) for queued compliance checks, then summarise every market's latest run.
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
type F = { kind: string; title: string; decision: string | null; hub: { next_due: string | null; frequency: string } | null; official: { next_due: string | null; frequency: string | null; note: string | null; confidence: string | null } };
(async () => {
  const end = Date.now() + 45 * 60_000;
  for (;;) {
    const { data } = await db.from("obligation_verifications").select("status").in("status", ["queued", "running"]);
    if (!data?.length || Date.now() > end) break;
    await new Promise((r) => setTimeout(r, 60_000));
  }
  const { data: runs } = await db.from("obligation_verifications").select("market_id,status,error,findings,notes,created_at").order("created_at", { ascending: false });
  const { data: ms } = await db.from("markets").select("id,code");
  const seen = new Set<string>();
  for (const r of runs ?? []) {
    const k = r.market_id ?? "GRP"; if (seen.has(k)) continue; seen.add(k);
    const fs = (r.findings ?? []) as F[];
    const c = (x: string) => fs.filter((f) => f.kind === x).length;
    console.log(`\n=== ${ms?.find((m) => m.id === r.market_id)?.code ?? "GRP"}: ${r.status}${r.error ? " " + r.error.slice(0, 200) : ""} | wrong ${c("difference")}, n/a ${c("not_applicable")}, ?? ${c("uncertain")}, ok ${c("match")}, internal ${c("internal")}, missing ${c("new")}`);
    for (const f of fs.filter((f) => ["difference", "not_applicable"].includes(f.kind)))
      console.log(` - [${f.kind}] ${f.title}: Hub ${f.hub?.frequency} ${f.hub?.next_due} -> ${f.official.frequency} ${f.official.next_due} (${f.official.confidence}) ${f.official.note?.slice(0, 160) ?? ""}`);
    if (r.notes) console.log(" NOTES:", String(r.notes).slice(0, 700));
  }
})();
