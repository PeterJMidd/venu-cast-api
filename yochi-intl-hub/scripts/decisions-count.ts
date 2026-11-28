// Same queries as lib/decisions.ts, run with the service key, to check every source resolves.
import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const q = {
    ov: db.from("obligation_verifications").select("id,market_id,created_at,status,findings").eq("status", "done"),
    fv: db.from("fee_verifications").select("id,market_id,created_at,status,findings,document_title").eq("status", "done"),
    lt: db.from("late_payment_terms").select("market_id,rate_basis,rate_pct,clause_ref").eq("status", "proposed"),
    ev: db.from("events").select("id,market_id,title,starts_on,suggestion").not("suggestion", "is", null).is("document_id", null).limit(200),
    wht: db.from("wht_items").select("org,credit_note,market_id,suggestion,certificate_status").not("suggestion", "is", null).neq("certificate_status", "received").limit(200),
    props: db.from("proposals").select("id,market_id,title,reason,suggested_due,priority").eq("status", "pending").limit(300),
    mk: db.from("markets").select("id,name").eq("confirmed", false),
    ct: db.from("contacts").select("id,full_name,organisation").eq("approved", false).limit(200),
  };
  for (const [k, p] of Object.entries(q)) { const { data, error } = await p; console.log(k, error ? `ERROR ${error.message}` : data?.length); }
  const { data: pr } = await db.from("proposals").select("priority").eq("status", "pending");
  console.log("proposal priorities", [...new Set((pr ?? []).map((x) => x.priority))].join(","));
  const { data: fv } = await db.from("fee_verifications").select("market_id,created_at,findings").eq("status", "done");
  console.log("fee findings undecided", (fv ?? []).flatMap((r) => (r.findings as { decision: string | null; kind: string }[])).filter((f) => !f.decision && f.kind !== "match").length);
})();
