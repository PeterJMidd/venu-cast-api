// One-off: build Oct-26 P&L packs + this week's briefing against the live Hub.
import { createClient } from "@supabase/supabase-js";
import { buildPack } from "../lib/pnl";
import { generateBriefing } from "../lib/briefing";
async function main() {
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" }, auth: { persistSession: false } });
  const { data: ms } = await db.from("markets").select("id,code").not("sales_source", "is", null);
  for (const m of ms ?? []) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    try { console.log(JSON.stringify(await buildPack(db as any, m.id, "2026-10", null, true))); } catch (e) { console.log("FAIL", m.code, (e as Error).message); }
  }
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  console.log(JSON.stringify(await generateBriefing(db as any)));
  const { data: sg } = await db.from("pnl_packs").select("data,commentary,currency").eq("period", "2026-10-01").order("generated_at").limit(3);
  for (const p of sg ?? []) {
    const lines = (p.data as { lines: { label: string; values: number[] }[] }).lines.map((l) => `${l.label}: ${l.values.join(" | ")}`).join("\n");
    console.log(`\n==== ${p.currency}\n${lines}\n---\n${(p.commentary ?? "").slice(0, 1500)}`);
  }
  const { data: b } = await db.from("briefings").select("body").order("week_start", { ascending: false }).limit(1).single();
  console.log("\n==== BRIEFING\n" + (b?.body ?? "").slice(0, 3500));
}
main().catch((e) => { console.error("FAILED", e?.message ?? e); process.exit(1); });
