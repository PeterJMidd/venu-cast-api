import { sbAdmin } from "../lib/supabase/server";
import { SUGGESTED, processKnowledgeQueue } from "../lib/knowledgegen";
(async () => { const db = sbAdmin();
  const { data: me } = await db.from("profiles").select("id").eq("email", "peterm@yochi.com.au").single();
  await db.from("knowledge_jobs").insert(SUGGESTED.map((s) => ({ topic: s.topic, country: s.country, status: "queued", created_by: me!.id })));
  for (;;) { const n = await processKnowledgeQueue(db, 3); if (!n) break; }
  const { data } = await db.from("knowledge_jobs").select("topic,status,error").order("created_at");
  for (const j of data ?? []) console.log(j.status, "|", j.topic.slice(0, 80), "|", j.error ?? "");
})();
