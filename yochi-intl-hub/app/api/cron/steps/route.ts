import { aiPaused } from "@/lib/ai";
import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { runSteps } from "@/lib/dailysteps";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 800;

// Every 5 minutes: run the morning job's queued steps in order (lib/dailysteps.ts). Idle most of the day.
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  if (await aiPaused()) return NextResponse.json({ ok: true, paused: "The Hub's AI is paused to save API spend" });
  const db = sbAdmin();
  const started = new Date().toISOString();
  try {
    const r = await runSteps(db);
    const failed = r.ran.filter((s) => !s.ok);
    await heartbeat(db, "steps", { ok: true, stats: r, started });   // a failed step is shown on its own, not as a failed job
    return NextResponse.json({ ok: true, ...r, failed: failed.length });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await heartbeat(db, "steps", { ok: false, error: msg, started });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
