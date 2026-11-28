// Accept a "new" finding adjusted to weekly + partner-owed; check the calendar; clean up.
import { createClient } from "@supabase/supabase-js";
import { decideObligation, schedule } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const f = { id: crypto.randomUUID(), obligation_id: null, title: "ZZ TEST weekly report", kind: "new", hub: null, decision: null,
    official: { frequency: "monthly", next_due: "2026-11-30", due_rule: "first working day after week end", authority: null, entity: null, stream: "commercial", owed_by: "us",
      entity_facts: null, source_url: null, quote: null, confidence: null, note: null } };
  const { data: run } = await db.from("obligation_verifications").insert({ market_id: null, status: "done", findings: [f] }).select("id").single();
  let id: string | null = null;
  try {
    console.log("result", await decideObligation(db as never, run!.id, f.id, "accept", "test", { frequency: "weekly", next_due: "2026-11-30", owed_by: "partner" }));
    const { data: ob } = await db.from("obligations").select("id,frequency,owed_by,first_due,needs_verification").eq("title", "ZZ TEST weekly report").single();
    id = ob!.id;
    const { data: ev } = await db.from("events").select("starts_on").eq("obligation_id", id).order("starts_on");
    console.log("ob", JSON.stringify(ob), "\nevents", ev!.length, ev![0]?.starts_on, "->", ev![ev!.length - 1]?.starts_on);
    console.log("ts schedule", schedule("2026-11-30", "weekly", "2026-11-29", "2026-12-21").join(","), "| half-yearly", schedule("2026-08-31", "half_yearly", "2026-01-01", "2027-12-31").join(","));
  } finally {
    if (id) await db.from("obligations").delete().eq("id", id);
    await db.from("obligation_verifications").delete().eq("id", run!.id);
    console.log("cleaned up", (await db.from("events").select("id", { count: "exact", head: true }).eq("title", "ZZ TEST weekly report")).count);
  }
})();
