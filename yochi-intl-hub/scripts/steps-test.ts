// Runner test on one harmless step dated yesterday: insert, run, show, remove.
import { sbAdmin } from "../lib/supabase/server";
import { runSteps } from "../lib/dailysteps";
(async () => {
  const db = sbAdmin();
  const { data: ins, error } = await db.from("daily_steps").insert({ run_date: "2026-11-29", seq: 10, step: "inventory" }).select("id").single();
  if (error) throw new Error(error.message);
  console.log("run 1", JSON.stringify(await runSteps(db)));
  console.log("run 2 (nothing left)", JSON.stringify(await runSteps(db)));
  console.log("row", JSON.stringify((await db.from("daily_steps").select("*").eq("id", ins!.id).single()).data));
  await db.from("daily_steps").delete().eq("id", ins!.id);
})();
