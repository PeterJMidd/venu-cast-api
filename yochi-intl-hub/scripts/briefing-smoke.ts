import { createClient } from "@supabase/supabase-js";
import { summariseDecisions } from "../lib/decisioncount";
import { generateBriefing } from "../lib/briefing";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const d = await summariseDecisions(db as never);
  console.log("total", d.total, JSON.stringify(d.groups), "obligations", JSON.stringify(d.obligations), "critical", d.urgent.filter((u) => u.severity === "critical").length, "wrong", d.wrong_dates.length);
  const r = await generateBriefing(db as never);
  const { data } = await db.from("briefings").select("body").eq("week_start", r.week_start).single();
  console.log("\n" + data!.body);
})();
