// Build the compliance register workbook from live data and save it (service key = all markets).
import { createClient } from "@supabase/supabase-js";
import { writeFileSync } from "node:fs";
import { buildRegisterWorkbook } from "../lib/registerexport";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const r = await buildRegisterWorkbook(db);
  const out = process.env.OUT ?? "register_test.xlsx";
  writeFileSync(out, Buffer.from(r.buffer as ArrayBuffer));
  console.log("wrote", out, JSON.stringify(r.counts));
})();
