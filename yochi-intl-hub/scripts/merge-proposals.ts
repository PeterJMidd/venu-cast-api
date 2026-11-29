// Fold repeated email proposals together, and into tasks that already cover them. DRY=1 lists without changing.
// Run: py scripts/run-live.py scripts/merge-proposals.ts
import { createClient } from "@supabase/supabase-js";
import { mergeProposals } from "../lib/proposalmerge";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const s = await mergeProposals(db as never, { dry: process.env.DRY === "1" });
  const ids = s.ops.flatMap((o) => [o.id, o.into_proposal].filter(Boolean)) as string[];
  const titles = new Map<string, string>();
  for (let i = 0; i < ids.length; i += 150) for (const p of (await db.from("proposals").select("id,title").in("id", ids.slice(i, i + 150))).data ?? []) titles.set(p.id, p.title);
  const tids = s.ops.map((o) => o.into_task).filter(Boolean) as string[];
  for (let i = 0; i < tids.length; i += 150) for (const a of (await db.from("actions").select("id,title").in("id", tids.slice(i, i + 150))).data ?? []) titles.set(a.id, a.title);
  console.log(`pending ${s.pending}: ${s.into_proposal} folded into another proposal, ${s.into_task} into existing tasks${process.env.DRY === "1" ? " (dry run)" : ""}`);
  for (const o of s.ops) console.log(`- ${titles.get(o.id)}\n    -> ${o.into_task ? "TASK " : ""}${titles.get((o.into_task ?? o.into_proposal)!)}  (${o.reason})`);
})();
