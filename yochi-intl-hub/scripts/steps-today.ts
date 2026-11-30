import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const d = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const { data } = await sbAdmin().from("daily_steps").select("step,status,started_at,finished_at,error").eq("run_date", d).order("started_at", { nullsFirst: false });
  for (const s of data ?? []) console.log(s.step.padEnd(12), s.status.padEnd(8), (s.started_at ?? "").slice(11, 19), (s.error ?? "").slice(0, 100));
}
main().catch((e) => { console.error(e); process.exit(1); });
