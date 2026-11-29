// Run the learning loop once (same as the morning job) and print what it learned. Run: py scripts/run-live.py scripts/learn-now.ts
// DRY=1 only prints the signals it would read.
import { createClient } from "@supabase/supabase-js";
import { gatherSignals, runLearning, signalCounts } from "../lib/learning";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  if (process.env.DRY) { const s = await gatherSignals(db as never, new Date(Date.now() - 14 * 86400_000).toISOString()); console.log(JSON.stringify(signalCounts(s)), JSON.stringify(s, null, 1).slice(0, 6000)); return; }
  console.log(JSON.stringify(await runLearning(db as never)));
  const { data } = await db.from("learned_rules").select("scope,rule,evidence,markets(code)").eq("status", "active").order("created_at");
  for (const r of data ?? []) console.log(`- [${r.scope}${(r.markets as unknown as { code: string } | null)?.code ? " " + (r.markets as unknown as { code: string }).code : ""}] ${r.rule}\n    why: ${r.evidence}`);
  const { data: run } = await db.from("learning_runs").select("summary").order("started_at", { ascending: false }).limit(1).single();
  console.log("\nSUMMARY:", run?.summary);
})();
