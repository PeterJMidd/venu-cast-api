// Live check of the AI meter: one tiny call through claude("metertest"), then shows what was recorded and deletes it.
import { claude } from "../lib/ai";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const t0 = new Date().toISOString();
  try {
    const r = await claude("metertest").messages.create({ model: "claude-haiku-5-5", max_tokens: 20, messages: [{ role: "user", content: "Say OK." }] });
    console.log("call ok:", r.usage);
  } catch (e) { console.log("call failed:", e instanceof Error ? e.message.slice(0, 160) : e); }
  await new Promise((r) => setTimeout(r, 1500));
  const db = sbAdmin();
  const { data } = await db.from("ai_usage").select("*").eq("job", "metertest").gte("at", t0);
  console.log("recorded:", JSON.stringify(data));
  await db.from("ai_usage").delete().eq("job", "metertest");
}
main().catch((e) => { console.error(e); process.exit(1); });
