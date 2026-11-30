// Shows the AI gate: paused?, today's metered spend (Melbourne day) and the daily cap.
import { sbAdmin } from "../lib/supabase/server";
import { gateReason } from "../lib/ai";
async function main() {
  const { data, error } = await sbAdmin().rpc("ai_gate");
  if (error) throw error;
  console.log(JSON.stringify(data), "->", gateReason({ paused: !!data.paused, cap: Number(data.cap), spent_today: Number(data.spent_today) }) ?? "AI calls go ahead");
}
main().catch((e) => { console.error(e); process.exit(1); });
