// Delete db_errors rows written by tests (message starts "dberror_route_test" or mentions no_such_column_test).
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const a = await db.from("db_errors").delete().like("message", "dberror_route_test%").select("id");
  const b = await db.from("db_errors").delete().like("message", "%no_such_column_test%").select("id");
  console.log("deleted", (a.data?.length ?? 0) + (b.data?.length ?? 0), a.error?.message ?? "", b.error?.message ?? "");
}
main();
