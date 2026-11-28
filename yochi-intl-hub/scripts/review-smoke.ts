// One-off: write October 2026 reviews for every reviewable market + the group review.
import { createClient } from "@supabase/supabase-js";
import { buildGroupReview, buildMarketReview, reviewableMarkets } from "../lib/review";
async function main() {
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" }, auth: { persistSession: false } });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const d = db as any;
  const ms = await reviewableMarkets(d);
  await Promise.all(ms.map(async (m) => {
    try { console.log(JSON.stringify(await buildMarketReview(d, m.id, "2026-10", null))); } catch (e) { console.log("FAIL", m.code, (e as Error).message); }
  }));
  console.log(JSON.stringify(await buildGroupReview(d, "2026-10", null)));
  const { data: g } = await db.from("market_reviews").select("body").is("market_id", null).eq("period", "2026-10-01").single();
  console.log("\n==== GROUP\n" + (g?.body ?? "").slice(0, 5000));
}
main().catch((e) => { console.error("FAILED", e?.message ?? e); process.exit(1); });
