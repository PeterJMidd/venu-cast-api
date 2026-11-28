// One-off: run the email-drop scan against the live Hub (env supplied by caller).
import { createClient } from "@supabase/supabase-js";
import { scanEmailDrop } from "../lib/emailscan";

async function main() {
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" }, auth: { persistSession: false } });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  console.log(JSON.stringify(await scanEmailDrop(db as any)));
}
main().catch((e) => { console.error("FAILED", e?.message ?? e); process.exit(1); });
