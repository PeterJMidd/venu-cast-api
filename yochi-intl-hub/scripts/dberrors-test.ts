// Live check for failed-call recording: makes two deliberately failing calls (a read of a column that doesn't exist,
// an update of one), a .maybeSingle() with no row (must NOT be recorded), checks what landed in db_errors and what
// Health says, then deletes the test rows. LIST=1 just lists the last day's recorded failures.
import { sbAdmin } from "../lib/supabase/server";
import { checkHealth } from "../lib/health";

async function main() {
  const db = sbAdmin();
  if (process.env.LIST) {
    const { data } = await db.from("db_errors").select("*").order("at", { ascending: false }).limit(50);
    console.log(JSON.stringify(data, null, 1));
    return;
  }
  const t0 = new Date().toISOString();
  const r1 = await db.from("actions").select("no_such_column_test").limit(1);
  const r2 = await db.from("actions").update({ no_such_column_test: 1 } as never).eq("id", "00000000-0000-0000-0000-000000000000");
  const r3 = await db.from("actions").select("id").eq("id", "00000000-0000-0000-0000-000000000000").maybeSingle();
  const r4 = await db.from("actions").select("id").eq("id", "00000000-0000-0000-0000-000000000000").single();
  console.log("calls:", r1.error?.code, r2.error?.code, r3.error?.code ?? "no error", r4.error?.code);
  const { data: rows } = await db.from("db_errors").select("*").gte("at", t0);
  console.log("recorded:", JSON.stringify(rows?.map((r) => [r.method, r.target, r.status, r.code, r.message])));
  const h = (await checkHealth(db)).find((c) => c.area === "Database");
  console.log("health:", JSON.stringify(h));
  const { error } = await db.from("db_errors").delete().gte("at", t0).like("message", "%no_such_column_test%");
  console.log("cleaned up", error?.message ?? "ok");
}
main().catch((e) => { console.error("FAILED", e); process.exit(1); });
