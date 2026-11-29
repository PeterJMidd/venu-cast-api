import { NextResponse } from "next/server";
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
  const hour = Number(new Date().toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "numeric", hour12: false }));
  if (hour !== 7) return NextResponse.json({ ok: true, skipped: `not 7am in Melbourne (${hour})` });
  return NextResponse.json({ ok: true, ...(await sendExecUpdate(sbAdmin())) });
}
