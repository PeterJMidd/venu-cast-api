import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data } = await db.from("fee_verifications").select("id,market_id,created_at,executed,document_title,findings,markets(code)").eq("status", "done").order("created_at", { ascending: false });
  const seen = new Set<string>();
  for (const r of data ?? []) {
    if (seen.has(r.market_id)) continue; seen.add(r.market_id);
    const f = (r.findings as any[]).filter((x) => !x.decision);
    const by: Record<string, number> = {}; for (const x of f) by[x.kind] = (by[x.kind] ?? 0) + 1;
    console.log(`\n${(r as any).markets?.code} ${r.created_at.slice(0, 10)} executed=${r.executed} ${r.document_title?.slice(0, 60)} ${JSON.stringify(by)}`);
    for (const x of f.filter((x) => x.kind !== "match").slice(0, 25)) console.log(`  [${x.kind}] ${x.fee_type} hub=${JSON.stringify(x.hub && { r: x.hub.rate_pct, a: x.hub.amount, c: x.hub.currency })} agr=${JSON.stringify(x.agreement && { r: x.agreement.rate_pct, a: x.agreement.amount, c: x.agreement.currency, b: x.agreement.basis?.slice(0, 40) })} ${x.clause ?? ""}`);
  }
})();
