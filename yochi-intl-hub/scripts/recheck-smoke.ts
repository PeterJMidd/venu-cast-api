// Re-check one playbook end to end (queue -> agent -> page updated, old text versioned).
import { createClient } from "@supabase/supabase-js";
import { queueRefreshes, processKnowledgeQueue } from "../lib/knowledgegen";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } }) as never;
(async () => {
  const d = db as ReturnType<typeof createClient>;
  const { data: vs0 } = await d.from("knowledge_versions").select("id,knowledge_id");
  console.log("versions after migration:", vs0?.length);
  const { data: k } = await d.from("knowledge").select("id,title,body,reviewed_at").ilike("title", "Changing the responsible party%").single();
  console.log("page:", k!.title, "len", k!.body.length, "reviewed", k!.reviewed_at, "has old tail", k!.body.includes("_Earlier version_"));
  console.log("due today (dry):", await queueRefreshes(db, { max: 0 }));
  console.log("queued:", await queueRefreshes(db, { ids: [k!.id], max: 1 }));
  const t = Date.now();
  await processKnowledgeQueue(db, 1);
  const { data: job } = await d.from("knowledge_jobs").select("status,error").eq("knowledge_id", k!.id).eq("kind", "refresh").order("created_at", { ascending: false }).limit(1).single();
  const { data: k2 } = await d.from("knowledge").select("body,reviewed_at,last_change_note").eq("id", k!.id).single();
  const { count } = await d.from("knowledge_versions").select("id", { count: "exact", head: true }).eq("knowledge_id", k!.id);
  console.log("job:", job, "secs", Math.round((Date.now() - t) / 1000));
  console.log("after: len", k2!.body.length, "reviewed", k2!.reviewed_at, "versions", count, "sections", (k2!.body.match(/^## /gm) ?? []).length);
  console.log("WHAT CHANGED:\n" + k2!.last_change_note);
})();
