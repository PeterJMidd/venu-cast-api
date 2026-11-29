// Tasks the Hub created that never reached Asana, and the project each would go to. PUSH=1 flags them for the next Asana sync.
// Run: py scripts/run-live.py scripts/asana-backlog.ts
import { createClient } from "@supabase/supabase-js";
import { pickProject, type RouteProject } from "../lib/asana";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const [{ data: t }, { data: p }, { data: m }] = await Promise.all([db.from("actions").select("id,title,stream,market_id,recurrence_parent_id").is("asana_gid", null).not("status","in","(done,cancelled)"), db.from("asana_projects").select("gid,name,push_new,route_keywords,route_markets,route_streams,route_priority").eq("sync_enabled", true), db.from("markets").select("id,code")]);
  const { data: ev } = await db.from("events").select("action_id").not("action_id","is",null).not("obligation_id","is",null); const cal = new Set((ev ?? []).map((e) => e.action_id));
  const todo = (t ?? []).filter((a) => !cal.has(a.id) && !a.recurrence_parent_id); const by: Record<string, string[]> = {};
  for (const a of todo) { const pr = pickProject({ title: a.title, stream: a.stream, market_code: m?.find((x) => x.id === a.market_id)?.code ?? null }, (p ?? []) as RouteProject[]); (by[pr?.name ?? "(none)"] ??= []).push(a.title.slice(0, 70)); }
  console.log("not in Asana", t?.length, "| calendar/recurring (stay out)", (t?.length ?? 0) - todo.length, "| would push", todo.length); for (const [k, v] of Object.entries(by)) console.log(`\n${k} (${v.length})\n  - ${v.join("\n  - ")}`);
  if (process.env.PUSH === "1") { const { error } = await db.from("actions").update({ sync_dirty: true }).in("id", todo.map((a) => a.id)); console.log("flagged for the next Asana sync", error?.message ?? todo.length); } })();
