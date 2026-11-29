// Load the Asana workspace people (read-only from Asana) and link Hub users to them.
import { createClient } from "@supabase/supabase-js";
import { refreshAsanaUsers } from "../lib/asanacomments";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log("asana users", await refreshAsanaUsers(db as never, true));
  const { data } = await db.from("profiles").select("full_name,email,asana_user_gid").eq("is_active", true);
  for (const p of data ?? []) console.log(p.full_name ?? p.email, p.asana_user_gid ? "linked" : "NOT IN ASANA");
})();
