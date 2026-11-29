// Re-run the recharge check (the same work the morning job does: lake -> recharge_summary / recharge_invoices) and
// show the result plus any recharge save failure recorded in the last hour.
import { sbAdmin } from "../lib/supabase/server";
import { runRecharges } from "../lib/recharges";
async function main() {
  const db = sbAdmin();
  const t0 = new Date().toISOString();
  console.log(JSON.stringify(await runRecharges(db)).slice(0, 600));
  const { data } = await db.from("db_errors").select("target,code,message").gte("at", t0);
  console.log("db errors during run:", JSON.stringify(data));
  const { count } = await db.from("recharge_invoices").select("*", { count: "exact", head: true });
  console.log("recharge_invoices rows", count);
}
main();
