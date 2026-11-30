import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const { data } = await sbAdmin().from("job_heartbeats").select("job,last_start,last_ok,last_error,last_stats").in("job", ["exec", "email", "agents", "steps"]);
  for (const h of data ?? []) console.log(h.job, h.last_start, "ok:", h.last_ok, (h.last_error ?? "").slice(0, 160), JSON.stringify(h.last_stats ?? {}).slice(0, 120));
}
main().catch((e) => { console.error(e); process.exit(1); });
