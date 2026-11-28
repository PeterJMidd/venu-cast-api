// Load royalty invoices (fee check), compute days late / interest, and unit-check the maths.
import { createClient } from "@supabase/supabase-js";
import { runFeeCheck } from "../lib/feecheck";
import { computeInterest, interestFor, royaltyDue } from "../lib/lateinterest";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log("royaltyDue Oct->15:", royaltyDue("2026-10", 15), "| Jan->31:", royaltyDue("2027-01", 31));
  console.log("10% monthly, 1000 for 365d:", interestFor(1000, 10, "monthly", 365), "(expect ~104.71) | simple 30d:", interestFor(1000, 10, "simple", 30), "(8.22) | daily 365d:", interestFor(1000, 10, "daily", 365), "(105.16)");
  if (process.argv[2] !== "skipfee") console.log("fee check:", JSON.stringify(await runFeeCheck(db as never)));
  console.log("interest rows:", await computeInterest(db as never));
  const { data } = await db.from("fee_invoices").select("invoice_number,kind,period,due_date,currency,outstanding,days_late,interest_accrued,interest_note,markets(code)").gt("outstanding", 0).order("due_date");
  for (const i of data ?? []) console.log((i as any).markets?.code, i.invoice_number, i.kind, i.period ?? "", "due", i.due_date, i.currency, i.outstanding, "late", i.days_late, "int", i.interest_accrued, "|", (i.interest_note ?? "").slice(0, 110));
})();
