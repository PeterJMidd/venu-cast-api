// Take today's metrics snapshot now. Run: py scripts/run-live.py scripts/metrics-snapshot.ts
import { createClient } from "@supabase/supabase-js";
import { snapshotMetrics } from "../lib/metrics";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { console.log("rows", await snapshotMetrics(db as never)); console.log(JSON.stringify((await db.from("daily_metrics").select("day,metrics").eq("market_key","ALL")).data)); })();
