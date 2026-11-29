// Print one morning step's latest status: STEP=tidy py scripts/run-live.py scripts/step-status.ts
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const { data } = await sbAdmin().from("daily_steps").select("run_date,step,status,attempts,started_at,finished_at,error,stats")
    .eq("step", process.env.STEP ?? "tidy").order("run_date", { ascending: false }).limit(1).maybeSingle();
  console.log(`STATUS=${data?.status}`);
  console.log(JSON.stringify(data));
}
main();
