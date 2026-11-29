// Propose Xero supplier names for firms (to Decisions). Run: py scripts/run-live.py scripts/xero-names.ts
import { createClient } from "@supabase/supabase-js";
import { suggestXeroNames } from "../lib/xeromatch";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { console.log(JSON.stringify(await suggestXeroNames(db as never)));
  const { data } = await db.from("xero_name_suggestions").select("xero_name,spend,invoices,entities,reason,firms(name)").eq("status", "pending").order("spend", { ascending: false });
  for (const x of (data ?? []) as any[]) console.log(`- ${x.firms?.name} <- "${x.xero_name}" (${x.invoices} inv, AUD ${Math.round(x.spend)}; ${x.entities}): ${x.reason}`); })();
