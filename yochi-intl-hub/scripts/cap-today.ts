// Set today's (Melbourne) one-day AI cap. CAP=60
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const day = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const cap = process.env.CAP ?? "60";
  const { error } = await db.from("app_flags").upsert({ key: "ai_cap_today", value: `${day}:${cap}`, note: process.env.NOTE ?? `Peter raised ${day} only`, updated_at: new Date().toISOString() });
  if (error) throw error;
  console.log("gate:", JSON.stringify((await db.rpc("ai_gate")).data));
}
main().catch((e) => { console.error(e); process.exit(1); });
