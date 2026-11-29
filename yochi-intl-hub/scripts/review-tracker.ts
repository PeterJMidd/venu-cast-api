// Review the Signed Agreements Tracker against the Hub and print what it proposes.
import { createClient } from "@supabase/supabase-js";
import { reviewSource, type SourceFinding } from "../lib/sourcesync";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: f } = await db.from("source_files").select("item_id,path").like("path", "%Signed agreements tracker/Yochi_Signed_Agreements_Tracker_v3.xlsx").single();
  const t = Date.now();
  const r = await reviewSource(db as never, f!.item_id, process.env.DRIVE_ID!);
  const { data: row } = await db.from("source_files").select("review_status,error,review_id").eq("item_id", f!.item_id).single();
  console.log(JSON.stringify(r), row?.review_status, row?.error ?? "", Math.round((Date.now() - t) / 1000) + "s");
  const { data: rv } = await db.from("source_reviews").select("summary,findings").eq("id", row!.review_id).single();
  console.log("SUMMARY:", rv?.summary);
  const by: Record<string, number> = {};
  for (const x of (rv?.findings ?? []) as SourceFinding[]) by[x.kind] = (by[x.kind] ?? 0) + 1;
  console.log("BY KIND", JSON.stringify(by));
  for (const x of (rv?.findings ?? []) as SourceFinding[]) console.log(`- [${x.kind}/${x.severity}] ${x.title}${x.due ? ` (due ${x.due})` : ""}${x.field !== "none" ? ` {${x.field}=${x.value}}` : ""}\n    ${x.detail.slice(0, 220)}`);
})();
