import { aiPaused } from "@/lib/ai";
import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";
import { sendExecUpdate } from "@/lib/execupdate";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// The 7am exec update. Vercel cron runs in UTC, so it is scheduled at 20:00 UTC (7am AEDT) and 21:00 UTC (7am AEST)
// and only sends when it is 7am in Melbourne (daylight saving or not), once a day.
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  if (await aiPaused()) return NextResponse.json({ ok: true, paused: "The Hub's AI is paused to save API spend" });
  const hour = Number(new Date().toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "numeric", hour12: false }));
  if (hour !== 7) return NextResponse.json({ ok: true, skipped: `not 7am in Melbourne (${hour})` });
  const db = sbAdmin();
  try {
    const r = await sendExecUpdate(db);
    await heartbeat(db, "exec", { ok: true, stats: r });
    return NextResponse.json({ ok: true, ...r });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await heartbeat(db, "exec", { ok: false, error: msg });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
