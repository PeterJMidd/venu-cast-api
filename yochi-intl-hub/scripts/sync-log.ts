import { sbAdmin } from "../lib/supabase/server";
(async () => {
  const db = sbAdmin();
  const { data, error } = await db.from("sync_log").select("*").eq("job", process.env.JOB ?? "daily").order("id", { ascending: false }).limit(8);
  if (error) console.log(error.message);
  for (const r of data ?? []) { const k = Object.keys(r); const st = r.started_at ?? r.created_at; console.log(st, r.finished_at, r.finished_at ? Math.round((Date.parse(r.finished_at) - Date.parse(st)) / 1000) + "s" : "NOT FINISHED", r.ok, (r.error ?? "").slice(0, 80), JSON.stringify(r.stats).slice(0, 300)); }
})();
