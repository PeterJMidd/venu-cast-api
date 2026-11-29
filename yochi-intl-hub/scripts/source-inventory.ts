// First (or any) inventory of the SharePoint folder; queues the tracker + files changed since REVIEW_SINCE.
import { createClient } from "@supabase/supabase-js";
import { inventorySources } from "../lib/sourcesync";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const t = Date.now();
  console.log(JSON.stringify(await inventorySources(db as never, { reviewSince: process.env.REVIEW_SINCE ?? "2026-11-01" })), Math.round((Date.now() - t) / 1000) + "s");
  const { data } = await db.from("source_files").select("review_status,priority,market_id,path").is("deleted_at", null);
  const by: Record<string, number> = {}; for (const f of data ?? []) by[f.review_status] = (by[f.review_status] ?? 0) + 1;
  console.log("by status", JSON.stringify(by), "| with market", (data ?? []).filter((f) => f.market_id).length);
  console.log("first in queue:", (data ?? []).filter((f) => ["new", "changed"].includes(f.review_status)).sort((a, b) => a.priority - b.priority).slice(0, 6).map((f) => f.path).join("\n  "));
})();
