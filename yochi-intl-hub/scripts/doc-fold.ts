// Fold repeated document findings (DRY=1 lists only). MARKET=<uuid|GRP> limits to one market.
// Run: py scripts/run-live.py scripts/doc-fold.ts
import { createClient } from "@supabase/supabase-js";
import { foldFindings } from "../lib/docfold";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const s = await foldFindings(db as never, { dry: process.env.DRY === "1", market: process.env.MARKET });
  console.log(JSON.stringify({ open_before: s.open_before, into_finding: s.into_finding, into_hub: s.into_hub, by_market: s.by_market }));
  for (const o of s.ops.slice(0, Number(process.env.SHOW ?? 40))) console.log(`- ${o.title} [${o.file}]\n    -> ${o.to}  (${o.reason})`); })();
