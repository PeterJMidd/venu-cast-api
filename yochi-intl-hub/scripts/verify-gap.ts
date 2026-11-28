import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: ob } = await db.from("obligations").select("id,title,frequency,first_due,needs_verification,authority,entity,market_id,markets(code)").eq("is_active", true);
  console.log("obligations", ob?.length, "unverified", ob?.filter((o) => o.needs_verification).length);
  for (const o of ob ?? []) console.log(o.needs_verification ? "?" : "✓", (o as any).markets?.code ?? "GRP", o.frequency, o.first_due, o.title.slice(0, 70), "|", o.authority ?? "");
  const { data: ft } = await db.from("fee_terms").select("verified,verified_at");
  console.log("fee terms", ft?.length, "verified", ft?.filter((f) => f.verified).length);
  const { count } = await db.from("events").select("id", { count: "exact", head: true }).eq("kind", "deadline").gte("starts_on", "2026-11-29");
  console.log("future deadlines", count);
})();
