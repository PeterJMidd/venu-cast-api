// One-off: turn raw <br> in existing document-review findings into line breaks.
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
const tidy = (t: string) => (t ?? "").replace(/<br\s*\/?>/gi, "\n").replace(/<\/?(p|div|ul|li)>/gi, "\n").replace(/\n{3,}/g, "\n\n").trim();
(async () => {
  const { data } = await db.from("source_reviews").select("id,findings");
  for (const r of data ?? []) {
    const f = (r.findings as { detail: string; evidence: string }[]).map((x) => ({ ...x, detail: tidy(x.detail), evidence: tidy(x.evidence) }));
    await db.from("source_reviews").update({ findings: f }).eq("id", r.id);
  }
  console.log("tidied", data?.length);
})();
