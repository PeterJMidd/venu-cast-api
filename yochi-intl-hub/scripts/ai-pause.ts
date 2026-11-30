// The Hub's AI master switch. STATE=on pauses every Claude call (jobs hold; email waits in the drop folder);
// STATE=off resumes. No STATE: shows the current setting. NOTE="..." records why.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const state = process.env.STATE;
  if (state === "on" || state === "off") {
    await db.from("app_flags").upsert({ key: "ai_paused", value: state, note: process.env.NOTE ?? (state === "on" ? "Paused to save API spend" : "Resumed"), updated_at: new Date().toISOString() });
  }
  const { data } = await db.from("app_flags").select("*").eq("key", "ai_paused").maybeSingle();
  console.log("AI paused:", data?.value ?? "off", "|", data?.note ?? "", "|", data?.updated_at ?? "");
}
main().catch((e) => { console.error(e); process.exit(1); });
