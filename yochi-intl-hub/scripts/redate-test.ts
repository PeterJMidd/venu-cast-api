// Re-dating test on a throwaway obligation (no tasks, nothing synced). Cleans up after itself.
import { createClient } from "@supabase/supabase-js";
import { decideObligation } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: o } = await db.from("obligations").insert({ market_id: null, stream: "statutory", title: "ZZ TEST redate", frequency: "annual", first_due: "2027-06-30", needs_verification: true }).select("id").single();
  try {
    await db.rpc("generate_events", { p_months: 15 });
    const before = (await db.from("events").select("starts_on").eq("obligation_id", o!.id).order("starts_on")).data!.map((e) => e.starts_on);
    const f = { id: crypto.randomUUID(), obligation_id: o!.id, title: "ZZ TEST redate", kind: "difference", hub: { frequency: "annual", next_due: before[0], first_due: "2027-06-30" },
      official: { frequency: "quarterly", next_due: "2027-01-31", due_rule: "one month after quarter end", authority: "TEST", entity: null, stream: "statutory", entity_facts: "test", source_url: "https://example.org", quote: "q", confidence: "high", note: null }, decision: null };
    const { data: run } = await db.from("obligation_verifications").insert({ market_id: null, status: "done", findings: [f] }).select("id").single();
    console.log("before", before.join(","));
    console.log("result", await decideObligation(db as never, run!.id, f.id, "accept", "test"));
    const after = (await db.from("events").select("starts_on").eq("obligation_id", o!.id).order("starts_on")).data!.map((e) => e.starts_on);
    const ob = (await db.from("obligations").select("frequency,first_due,needs_verification,verified_by,due_rule").eq("id", o!.id).single()).data;
    console.log("after ", after.join(","), "\nob", JSON.stringify(ob));
    try { await decideObligation(db as never, run!.id, f.id, "accept", "test"); } catch (e) { console.log("second decision refused:", (e as Error).message); }
    await db.from("obligation_verifications").delete().eq("id", run!.id);
  } finally {
    await db.from("obligations").delete().eq("id", o!.id);
    console.log("cleaned up; leftover events:", (await db.from("events").select("id", { count: "exact", head: true }).eq("title", "ZZ TEST redate")).count);
  }
})();
