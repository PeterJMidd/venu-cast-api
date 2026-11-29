// Propose task tidy-ups now (same as the morning job) and list what is waiting. Proposes only - nothing changes until accepted.
// Run: py scripts/run-live.py scripts/tidy-check.ts
import { createClient } from "@supabase/supabase-js";
import { findTidyUps } from "../lib/hygiene";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log(JSON.stringify(await findTidyUps(db as never)));
  const { data } = await db.from("hygiene_findings").select("kind,reason,due_date,stream,actions:action_id(title),keep:other_action_id(title),markets(code),profiles:assignee_id(full_name)").eq("status", "pending").order("kind");
  for (const f of (data ?? []) as unknown as { kind: string; reason: string; due_date: string | null; stream: string | null; actions: { title: string }; keep: { title: string } | null; markets: { code: string } | null; profiles: { full_name: string } | null }[])
    console.log(`- [${f.kind}] ${f.actions.title}${f.keep ? ` -> keep "${f.keep.title}"` : ""}${f.markets ? ` -> ${f.markets.code}` : ""}${f.stream ? ` -> ${f.stream}` : ""}${f.due_date ? ` -> ${f.due_date}` : ""}${f.profiles ? ` -> ${f.profiles.full_name}` : ""}\n    ${f.reason}`);
})();
