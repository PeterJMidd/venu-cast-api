import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";
import { selectAll } from "@/lib/pages";
import { gateReason, jobLabel, melbDay, spendByDay, summariseSpend, type UsageRow } from "@/lib/ai";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

const COLS = "at,job,model,input,output,cache_read,cache_write,cost_usd,status,error";
// every one of the last n Melbourne days, with nothing spent on days with no calls (so the chart keeps its shape)
const lastDays = (have: { day: string; cost: number; calls: number }[], n: number) =>
  [...Array(n)].map((_, i) => melbDay(new Date(Date.now() - (n - 1 - i) * 86400_000).toISOString()))
    .map((day) => have.find((d) => d.day === day) ?? { day, cost: 0, calls: 0 });
const labelled =(s: ReturnType<typeof summariseSpend>) => ({ ...s, jobs: s.jobs.map((j) => ({ ...j, label: jobLabel(j.job) })) });

// GET: the AI gate (paused / cap / spent today), spend by day for 14 days, and today's and yesterday's spend by job
export async function GET() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  const since = new Date(Date.now() - 15 * 86400_000).toISOString();
  const [rows, { data: gate }, { data: flags }] = await Promise.all([
    selectAll<UsageRow>((a, b) => db.from("ai_usage").select(COLS).gte("at", since).order("id").range(a, b) as never),
    db.rpc("ai_gate"),
    db.from("app_flags").select("key,value,note,updated_at").in("key", ["ai_paused", "ai_daily_cap_usd", "ai_cap_today"]),
  ]);
  const today = melbDay(new Date().toISOString()), yesterday = melbDay(new Date(Date.now() - 86400_000).toISOString());
  const g = gate ? { paused: !!gate.paused, cap: Number(gate.cap) || 0, spent_today: Number(gate.spent_today) || 0 } : null;
  const flag = (k: string) => flags?.find((f) => f.key === k) ?? null;
  const override = flag("ai_cap_today")?.value?.startsWith(`${today}:`) ? Number(flag("ai_cap_today")!.value.split(":")[1]) : null;
  return NextResponse.json({
    gate: g, hold: gateReason(g), daily_cap: Number(flag("ai_daily_cap_usd")?.value ?? 0), cap_today: override, pause_note: flag("ai_paused")?.note ?? null,
    days: lastDays(spendByDay(rows), 14),
    today: labelled(summariseSpend(rows.filter((r) => melbDay(r.at) === today))),
    yesterday: labelled(summariseSpend(rows.filter((r) => melbDay(r.at) === yesterday))),
  });
}

// POST { pause: boolean } | { daily_cap: number } | { cap_today: number | null }: admin controls (recorded with who)
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const who = auth.me.full_name ?? auth.me.email;
  const when = new Date().toLocaleDateString("en-AU", { timeZone: "Australia/Melbourne", day: "numeric", month: "short", year: "2-digit" });
  const now = new Date().toISOString();
  const money = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 1000 ? Math.round(v * 100) / 100 : null);
  let row: { key: string; value: string; note: string } | null = null;
  if (typeof b.pause === "boolean") row = { key: "ai_paused", value: b.pause ? "on" : "off", note: `${b.pause ? "Paused" : "Resumed"} ${when} by ${who}` };
  else if ("daily_cap" in b) {
    const v = money(b.daily_cap);
    if (v === null) return NextResponse.json({ error: "The daily cap must be between US$0 and US$1,000 (0 = no cap)" }, { status: 400 });
    row = { key: "ai_daily_cap_usd", value: String(v), note: `Set ${when} by ${who}` };
  } else if ("cap_today" in b) {
    const today = melbDay(now);
    if (b.cap_today === null) row = { key: "ai_cap_today", value: "", note: `Cleared ${when} by ${who}` };
    else {
      const v = money(b.cap_today);
      if (v === null) return NextResponse.json({ error: "Today's cap must be between US$0 and US$1,000" }, { status: 400 });
      row = { key: "ai_cap_today", value: `${today}:${v}`, note: `Today only, set ${when} by ${who}` };
    }
  }
  if (!row) return NextResponse.json({ error: "Nothing to change" }, { status: 400 });
  const { error } = await db.from("app_flags").upsert({ ...row, updated_at: now });
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  return NextResponse.json({ ok: true, note: row.note, takes_effect: "within a minute" });
}
