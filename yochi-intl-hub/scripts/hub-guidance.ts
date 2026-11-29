// For the intl-hub-daily skill: add guidance notes to tasks (the agent follows them on every
// future plan and "Do it", and on similar tasks - this is how the review's learning sticks).
// INPUT = path to a JSON array of {action_id, note}. Notes are labelled as Claude's daily review.
// Run: INPUT=<file> py scripts/run-live.py scripts/hub-guidance.ts
import { createClient } from "@supabase/supabase-js";
import { readFileSync } from "node:fs";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const items: { action_id: string; note: string }[] = JSON.parse(readFileSync(process.env.INPUT!, "utf8"));
  let added = 0;
  for (const it of items.slice(0, 40)) {
    if (!it.action_id || !it.note?.trim()) continue;
    const { data: a } = await db.from("actions").select("id").eq("id", it.action_id).maybeSingle();
    if (!a) { console.log("no such task", it.action_id); continue; }
    const { error } = await db.from("action_guidance").insert({ action_id: a.id, body: `[Claude daily review] ${it.note.trim().slice(0, 2000)}`, created_by: null });
    if (error) console.log("failed", it.action_id, error.message); else added++;
  }
  console.log(JSON.stringify({ added }));
})();
