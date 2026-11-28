import { NextResponse } from "next/server";
import { cronOk } from "@/lib/auth";
import { processQueue } from "@/lib/agentqueue";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 800;

// Works through queued agent runs, a few at a time.
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const n = await processQueue(sbAdmin());
  return NextResponse.json({ ok: true, ran: n });
}
