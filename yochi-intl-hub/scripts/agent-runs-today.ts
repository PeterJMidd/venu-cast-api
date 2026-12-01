// Agent runs today (Melbourne): who/what triggered them.
import { sbAdmin } from "../lib/supabase/server";
const t = (at: string | null) => (at ? new Date(at).toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "2-digit", minute: "2-digit", hour12: false }) : "-");
async function main() {
  const db = sbAdmin();
  const day = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const { data, error } = await db.from("agent_runs").select("*").gte("created_at", new Date(`${day}T00:00:00+11:00`).toISOString()).order("created_at");
  if (error) throw error;
  console.log("cols", Object.keys(data?.[0] ?? {}).join(","));
  const g: Record<string, number> = {};
  for (const r of data ?? []) { const k = `${t(r.created_at).slice(0, 2)}h mode=${r.mode} batch=${r.batch_id ? "yes" : "no"} by=${r.created_by ?? r.source ?? "-"} ${r.status}`; g[k] = (g[k] ?? 0) + 1; }
  for (const [k, n] of Object.entries(g)) console.log(String(n).padStart(4), k);
}
main().catch((e) => { console.error(e); process.exit(1); });
