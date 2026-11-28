import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data } = await db.from("obligation_verifications").select("market_id,status,started_at,markets(code)").order("created_at", { ascending: false }).limit(8);
  for (const r of data ?? []) console.log((r as any).markets?.code ?? "GRP", r.status, r.started_at?.slice(11, 16) ?? "");
})();
