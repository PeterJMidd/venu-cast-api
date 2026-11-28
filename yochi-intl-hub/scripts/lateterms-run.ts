// Read every fee market's agreement for its late-payment terms (parallel), then print them.
import { createClient } from "@supabase/supabase-js";
import { findLateTerms } from "../lib/lateinterest";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: ft } = await db.from("fee_terms").select("market_id");
  const ids = [...new Set((ft ?? []).map((t) => t.market_id as string))];
  await Promise.all(ids.map((id) => findLateTerms(db as never, id)));
  const { data } = await db.from("late_payment_terms").select("*,markets(code)");
  for (const t of data ?? []) console.log(`\n=== ${(t as any).markets?.code}: ${t.status} | ${t.rate_pct ?? "-"}% ${t.compounding ?? ""} ${t.rate_basis ?? ""} | royalty day ${t.royalty_due_day ?? "-"} | ${t.clause_ref ?? ""}\n doc: ${t.document_title ?? ""}\n notes: ${t.notes ?? ""} ${t.error ?? ""}\n quote: ${(t.quote ?? "").slice(0, 400)}`);
})();
