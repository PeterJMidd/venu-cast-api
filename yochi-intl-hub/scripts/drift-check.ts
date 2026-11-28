// Which future deadlines sit on a drifted date, and which of those already have a task.
import { createClient } from "@supabase/supabase-js";
import { schedule } from "../lib/obligationverify";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const { data: obs } = await db.from("obligations").select("id,title,frequency,first_due").eq("is_active", true);
  const { data: evs } = await db.from("events").select("obligation_id,starts_on,action_id,status,document_id").gte("starts_on", today).not("obligation_id", "is", null);
  let bad = 0, withTask = 0;
  for (const o of obs ?? []) {
    const ok = new Set(schedule(o.first_due, o.frequency, "2026-01-01", "2028-12-31"));
    for (const e of (evs ?? []).filter((x) => x.obligation_id === o.id && !ok.has(x.starts_on))) {
      bad++; if (e.action_id || e.document_id) { withTask++; console.log("TASKED", o.title, e.starts_on, e.status); }
    }
  }
  console.log("schedule check:", schedule("2027-01-31", "quarterly", "2027-01-01", "2028-01-31").join(","));
  console.log("drifted future deadlines:", bad, "with a task or copy:", withTask, "of", evs?.length);
})();
