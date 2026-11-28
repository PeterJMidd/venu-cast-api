// Live: check one market's compliance dates (default SG). Read-only apart from the run row.
import { createClient } from "@supabase/supabase-js";
import { verifyObligations, schedule } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log("schedule test:", schedule("2027-01-31", "monthly", "2027-01-01", "2027-05-31").join(","), "|", schedule("2026-12-15", "quarterly", "2027-01-01", "2027-12-31").join(","));
  const code = process.argv[2] ?? "SG";
  const { data: m } = await db.from("markets").select("id").eq("code", code).single();
  // REUSE=1: re-run only the extraction on the latest failed run's saved research
  const { data: last } = await db.from("obligation_verifications").select("id,notes,status").eq("market_id", m!.id).order("created_at", { ascending: false }).limit(1).maybeSingle();
  const reuse = process.env.REUSE === "1" && last?.notes;
  const { data: run } = reuse ? { data: { id: last!.id } } : await db.from("obligation_verifications").insert({ market_id: m!.id, status: "running" }).select("id").single();
  const t = Date.now();
  await verifyObligations(db as never, run!.id, { reuseNotes: !!reuse });
  const { data: r } = await db.from("obligation_verifications").select("*").eq("id", run!.id).single();
  console.log("status", r.status, r.error ?? "", "secs", Math.round((Date.now() - t) / 1000));
  for (const f of r.findings) console.log(`\n[${f.kind}] ${f.title}\n  hub: ${f.hub ? `${f.hub.frequency} next ${f.hub.next_due}` : "-"} | verified: ${f.official.frequency} next ${f.official.next_due} (${f.official.confidence})\n  rule: ${f.official.due_rule}\n  facts: ${f.official.entity_facts}\n  src: ${f.official.source_url}\n  note: ${f.official.note}`);
  console.log("\nNOTES:", r.notes);
})();
