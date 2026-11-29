// Rate delivery risk now. QUIET=1 (first back-fill) rates without notifying owners. LIMIT env (default 200).
// Run: QUIET=1 py scripts/run-live.py scripts/risk-check.ts
import { createClient } from "@supabase/supabase-js";
import { assessRisk } from "../lib/riskradar";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log(JSON.stringify(await assessRisk(db as never, { limit: Number(process.env.LIMIT ?? 200), quiet: process.env.QUIET === "1", force: process.env.FORCE === "1" })));
  const { data } = await db.from("actions").select("title,due_date,risk,risk_note,risk_next_step").in("risk", ["late", "at_risk"]).not("status", "in", "(done,cancelled)").order("due_date").limit(400);
  for (const a of data ?? []) console.log(`- [${a.risk}] ${a.due_date} ${a.title}\n    ${a.risk_note}\n    NEXT: ${a.risk_next_step}`);
})();
