// Recalculate days late and interest on unpaid partner invoices now (the daily job does this each morning).
import { createClient } from "@supabase/supabase-js";
import { computeInterest } from "../lib/lateinterest";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log("rows", await computeInterest(db as never));
  const { data } = await db.from("fee_invoices").select("invoice_number,kind,days_late").gt("days_late", 0).order("days_late", { ascending: false });
  console.log((data ?? []).map((i) => `${i.invoice_number} (${i.kind}) ${i.days_late}d`).join(", "));
})();
