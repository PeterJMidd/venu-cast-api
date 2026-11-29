import { sbAdmin } from "../lib/supabase/server";
(async () => {
  const { data } = await sbAdmin().from("job_heartbeats").select("job,last_start,last_finish,last_ok,runs,failures,last_error,last_stats").order("job");
  for (const b of data ?? []) console.log(b.job.padEnd(8), b.last_finish, Math.round((Date.parse(b.last_finish) - Date.parse(b.last_start)) / 1000) + "s", "ok", b.last_ok, "runs", b.runs, "fails", b.failures, (b.last_error ?? "").slice(0, 120), JSON.stringify(b.last_stats).slice(0, 200));
})();
