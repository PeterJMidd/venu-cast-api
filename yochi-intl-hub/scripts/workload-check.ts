// Propose workload moves now (to Decisions) and list them. Run: py scripts/run-live.py scripts/workload-check.ts
import { createClient } from "@supabase/supabase-js";
import { proposeOwners, proposeRebalance } from "../lib/workload";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log(JSON.stringify(await proposeRebalance(db as never)), JSON.stringify(await proposeOwners(db as never)));
  const { data } = await db.from("hygiene_findings").select("kind,reason,due_date,actions:action_id(title,due_date,assignee_text,profiles:assignee_id(full_name)),profiles:assignee_id(full_name)").eq("status","pending").in("kind",["move_owner","move_date","no_owner"]);
  for (const f of (data ?? []) as unknown as {kind:string;reason:string;due_date:string|null;actions:{title:string;due_date:string|null;assignee_text:string|null;profiles:{full_name:string}|null};profiles:{full_name:string}|null}[])
    console.log(`- [${f.kind}] ${f.actions.title} (${f.actions.profiles?.full_name ?? f.actions.assignee_text}, due ${f.actions.due_date}) -> ${f.profiles?.full_name ?? f.due_date}\n    ${f.reason}`);
})();
