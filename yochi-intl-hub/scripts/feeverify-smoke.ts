// One-off: verify fee terms against the executed agreements for every market with fee terms.
import { createClient } from "@supabase/supabase-js";
import { verifyFees } from "../lib/feeverify";
async function main() {
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" }, auth: { persistSession: false } });
  const { data: ft } = await db.from("fee_terms").select("market_id");
  const ids = [...new Set((ft ?? []).map((x) => x.market_id))];
  await Promise.all(ids.map(async (id) => {
    const { data: run } = await db.from("fee_verifications").insert({ market_id: id, created_by: "92fc0d0e-3adb-41dd-a840-9de053f8a803" }).select("id").single();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    await verifyFees(db as any, run!.id);
  }));
  const { data: runs } = await db.from("fee_verifications").select("status,document_title,executed,findings,notes,error,markets(code)").order("created_at", { ascending: false }).limit(ids.length);
  for (const r of runs ?? []) {
    const f = (r.findings as { fee_type: string; kind: string; hub: Record<string, unknown> | null; agreement: Record<string, unknown> | null; clause: string | null }[]);
    console.log(`\n== ${(r.markets as unknown as { code: string }).code} | ${r.status} | executed=${r.executed} | ${r.document_title ?? ""} ${r.error ?? ""}`);
    for (const x of f) console.log(`  ${x.kind.padEnd(10)} ${x.fee_type.padEnd(13)} hub=${JSON.stringify(x.hub && { r: x.hub.rate_pct, a: x.hub.amount, c: x.hub.currency })} agr=${JSON.stringify(x.agreement && { r: x.agreement.rate_pct, a: x.agreement.amount, c: x.agreement.currency })} ${x.clause ?? ""}`);
    if (r.notes) console.log("  notes: " + String(r.notes).slice(0, 300));
  }
}
main().catch((e) => { console.error("FAILED", e?.message ?? e); process.exit(1); });
