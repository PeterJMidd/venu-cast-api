// Drain a large email-drop backlog (e.g. the six-month history export) faster than the 5-minute cron.
// Works from the newest files so it does not race the cron, which takes the oldest. Same rules as the cron.
// Run: ROUNDS=40 py scripts/run-live.py scripts/drain-drop.ts
process.env.DROP_NEWEST_FIRST = "1";
import { createClient } from "@supabase/supabase-js";
import { scanEmailDrop } from "../lib/emailscan";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const rounds = Number(process.env.ROUNDS ?? 40);
  const total: Record<string, number> = {};
  for (let i = 1; i <= rounds; i++) {
    const s = await scanEmailDrop(db as never);
    for (const [k, v] of Object.entries(s)) total[k] = (total[k] ?? 0) + (v as number);
    console.log(`round ${i}: ${JSON.stringify(s)}`);
    if (!s.files) break;
  }
  console.log("TOTAL", JSON.stringify(total));
})();
