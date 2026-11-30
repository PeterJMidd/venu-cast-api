import { aiPaused } from "@/lib/ai";
import { NextResponse } from "next/server";
import { cronOk } from "@/lib/auth";
import { runEmailScan } from "@/lib/emailrun";

export const fetchCache = "force-no-store";
export const maxDuration = 300;
export const dynamic = "force-dynamic";

// Every 5 minutes: triage new emails dropped by the Power Automate flow.
export async function GET(req: Request) {
  console.log("[cron/email] start", { auth: cronOk(req), hasSecret: !!process.env.CRON_SECRET });
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  if (await aiPaused()) return NextResponse.json({ ok: true, paused: "The Hub's AI is paused to save API spend" });
  return runEmailScan("email");
}

