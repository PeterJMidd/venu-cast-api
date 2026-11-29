// For the intl-hub-daily skill: print a task, its latest plan and its guidance notes. Read-only.
// Run: ACTION=<action id> py scripts/run-live.py scripts/show-plan.ts
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const id = process.env.ACTION!;
  const [{ data: a }, { data: plan }, { data: notes }, { data: comments }] = await Promise.all([
    db.from("actions").select("title,description,due_date,status,assignee_text,profiles:assignee_id(full_name),markets(name)").eq("id", id).single(),
    db.from("action_plans").select("body,source,updated_at").eq("action_id", id).order("updated_at", { ascending: false }).limit(1).maybeSingle(),
    db.from("action_guidance").select("body,created_at").eq("action_id", id).order("created_at"),
    db.from("comments").select("body,author_text,created_at").eq("action_id", id).order("created_at", { ascending: false }).limit(5),
  ]);
  console.log(JSON.stringify(a, null, 1));
  console.log(`\n== GUIDANCE (${notes?.length ?? 0})`); for (const n of notes ?? []) console.log(`- ${n.created_at.slice(0, 10)}: ${n.body}`);
  console.log("\n== RECENT UPDATES"); for (const c of comments ?? []) console.log(`- ${c.created_at.slice(0, 10)} ${c.author_text ?? "team"}: ${c.body.slice(0, 300)}`);
  console.log(`\n== LATEST PLAN (${plan?.source}, ${plan?.updated_at?.slice(0, 10)})\n${plan?.body ?? "(none)"}`);
})();
