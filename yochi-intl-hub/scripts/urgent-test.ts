// "Raise as an issue" on a throwaway finding; then clean up.
import { createClient } from "@supabase/supabase-js";
import { decideObligation } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const f = { id: crypto.randomUUID(), obligation_id: null, title: "ZZ TEST urgent problem", kind: "urgent", hub: null, decision: null,
    official: { frequency: null, next_due: "2026-12-15", due_rule: null, authority: null, entity: null, stream: "tax", severity: "critical", tracked: null,
      entity_facts: null, source_url: null, quote: null, confidence: null, note: "Test detail." } };
  const { data: run } = await db.from("obligation_verifications").insert({ market_id: null, status: "done", findings: [f] }).select("id").single();
  try {
    console.log("result", await decideObligation(db as never, run!.id, f.id, "accept", "test"));
    const { data: i } = await db.from("issues").select("title,severity,stream,raised_by,description").eq("source_ref", `ov:${run!.id}:${f.id}`).single();
    console.log(JSON.stringify(i));
  } finally {
    await db.from("issues").delete().eq("source_ref", `ov:${run!.id}:${f.id}`);
    await db.from("obligation_verifications").delete().eq("id", run!.id);
    console.log("cleaned up");
  }
})();
