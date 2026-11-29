// Recommend accept / set aside on open document findings and suggested contacts. FORCE=1 redoes existing ones.
// Run: py scripts/run-live.py scripts/recommend.ts
import { createClient } from "@supabase/supabase-js";
import { recommendChecks, recommendContacts, recommendFindings } from "../lib/recommend";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const force = process.env.FORCE === "1";
  if (process.env.ONLY !== "checks") console.log("findings", JSON.stringify(await recommendFindings(db as never, { limit: 2000, force })));
  if (process.env.ONLY !== "checks") console.log("contacts", JSON.stringify(await recommendContacts(db as never, { force })));
  console.log("checks", JSON.stringify(await recommendChecks(db as never, { force }))); })();
