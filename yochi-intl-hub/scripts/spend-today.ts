// Today's (Melbourne) AI spend by job/model and by hour, plus the last Opus calls.
import { sbAdmin } from "../lib/supabase/server";
const melbHour = (at: string) => new Date(at).toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "2-digit", minute: "2-digit", hour12: false });
async function main() {
  const db = sbAdmin();
  const day = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const start = new Date(`${day}T00:00:00+11:00`).toISOString();
  const rows: { at: string; job: string; model: string; cost_usd: number }[] = [];
  for (let from = 0; ; from += 1000) {
    const { data } = await db.from("ai_usage").select("at,job,model,cost_usd").gte("at", start).order("at").range(from, from + 999);
    rows.push(...((data ?? []) as any));
    if (!data || data.length < 1000) break;
  }
  const tot = rows.reduce((s, r) => s + Number(r.cost_usd), 0);
  console.log("day", day, "calls", rows.length, "total US$", tot.toFixed(2), "first", rows[0] && melbHour(rows[0].at));
  const hj: Record<string, number> = {};
  for (const r of rows) { const k = `${melbHour(r.at).slice(0, 2)}h ${r.job} ${r.model}`; hj[k] = (hj[k] ?? 0) + Number(r.cost_usd); }
  for (const [k, c] of Object.entries(hj)) if (c > 0.1) console.log(c.toFixed(2).padStart(7), k);
  const opus = rows.filter((r) => String(r.model).includes("opus"));
  console.log("opus total", opus.reduce((s, r) => s + Number(r.cost_usd), 0).toFixed(2), "last 5 opus calls:", opus.slice(-5).map((r) => `${melbHour(r.at)} ${r.job}`).join(", "));
}
main().catch((e) => { console.error(e); process.exit(1); });
