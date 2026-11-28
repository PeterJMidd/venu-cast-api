// Read-only health check of the email feeds, attachments and playbook freshness.
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: emails, error } = await db.from("email_items").select("mailbox,received_at,attachments,subject").order("received_at", { ascending: false }).limit(400);
  if (error) throw error;
  const by: Record<string, { n: number; last: string; withAtt: number }> = {};
  for (const e of emails ?? []) {
    const k = e.mailbox ?? "(none)";
    by[k] ??= { n: 0, last: e.received_at, withAtt: 0 };
    by[k].n++;
    if (Array.isArray(e.attachments) && e.attachments.length) by[k].withAtt++;
  }
  console.log("mailboxes (last 400):", JSON.stringify(by, null, 1));
  console.log("latest 5:", (emails ?? []).slice(0, 5).map((e) => `${e.received_at} ${e.mailbox} att=${Array.isArray(e.attachments) ? e.attachments.length : 0} ${String(e.subject).slice(0, 60)}`).join("\n"));
  const { data: kb } = await db.from("knowledge").select("*").limit(1);
  console.log("knowledge columns:", Object.keys(kb?.[0] ?? {}).join(","));
  const { data: all } = await db.from("knowledge").select("id,title,updated_at").order("updated_at");
  console.log("playbooks:", (all ?? []).length, (all ?? []).slice(0, 40).map((k) => `${String(k.updated_at).slice(0, 10)} ${k.title}`).join("\n"));
})();
