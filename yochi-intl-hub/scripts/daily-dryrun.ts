// Dry run: what the daily improvement would pick today (nothing is queued).
import { createClient } from "@supabase/supabase-js";
import { selectDaily } from "../lib/dailyimprove";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const s = await selectDaily(db as never);
  const ids = [...s.refresh, ...s.progress];
  const { data } = await db.from("actions").select("id,title,due_date").in("id", ids);
  const t = (id: string) => data?.find((a) => a.id === id);
  console.log(`REFRESH (${s.refresh.length}):`); for (const id of s.refresh) console.log(`  [${(s as any).reasons[id]}] ${t(id)?.due_date ?? "no date"} ${t(id)?.title?.slice(0, 80)}`);
  console.log(`PROGRESS (${s.progress.length}):`); for (const id of s.progress) console.log(`  ${t(id)?.due_date ?? ""} ${t(id)?.title?.slice(0, 80)}`);
})();
