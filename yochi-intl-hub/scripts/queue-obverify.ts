// Queue a compliance-date check for every market with obligations that has none yet (production cron runs them).
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: obs } = await db.from("obligations").select("market_id").eq("is_active", true);
  const keys = [...new Set((obs ?? []).map((o) => o.market_id as string | null))];
  const { data: runs } = await db.from("obligation_verifications").select("market_id,status");
  const todo = keys.filter((k) => !(runs ?? []).some((r) => r.market_id === k && ["done", "queued", "running"].includes(r.status)));
  const { data: me } = await db.from("profiles").select("id").eq("email", "peterm@yochi.com.au").single();
  if (todo.length) await db.from("obligation_verifications").insert(todo.map((k) => ({ market_id: k, status: "queued", created_by: me?.id })));
  const { data: ms } = await db.from("markets").select("id,code");
  console.log("queued:", todo.map((k) => ms?.find((m) => m.id === k)?.code ?? "GRP").join(", "));
})();
