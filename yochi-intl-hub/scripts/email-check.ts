// For the intl-hub-daily skill: which of these Outlook message ids are NOT yet in the Hub.
// INPUT = path to a JSON array of message ids. Read-only.
// Run: INPUT=<file> py scripts/run-live.py scripts/email-check.ts
import { createClient } from "@supabase/supabase-js";
import { readFileSync } from "node:fs";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const ids: string[] = JSON.parse(readFileSync(process.env.INPUT!, "utf8"));
  const have = new Set<string>();
  for (let i = 0; i < ids.length; i += 200) {
    const { data } = await db.from("email_items").select("graph_id").in("graph_id", ids.slice(i, i + 200));
    for (const d of data ?? []) have.add(d.graph_id);
  }
  const missing = ids.filter((id) => !have.has(id));
  console.log(JSON.stringify({ checked: ids.length, in_hub: have.size, missing }));
})();
