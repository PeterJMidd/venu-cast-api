// Run done detection once (also records what each task is waiting on). FORCE=1 re-reads every task with evidence in the last 30 days.
// DRY=1 prints verdicts without changing anything. LIMIT=n (default 24).
// Run: DRY=1 py scripts/run-live.py scripts/done-check.ts
import { createClient } from "@supabase/supabase-js";
import { detectDone } from "../lib/donedetect";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const r = await detectDone(db as never, { limit: Number(process.env.LIMIT ?? 24), dry: !!process.env.DRY, force: !!process.env.FORCE });
  const { preview, ...rest } = r;
  console.log(JSON.stringify(rest));
  for (const p of preview) console.log(`- [${p.route} | ${p.verdict}/${p.confidence}] ${p.task}\n    ${p.evidence.slice(0, 300)}${p.waiting ? `
    WAITING ${p.waiting}` : ""}`);
})();
