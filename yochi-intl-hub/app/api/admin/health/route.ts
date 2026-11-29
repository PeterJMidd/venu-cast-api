import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { checkHealth } from "@/lib/health";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET: the Hub's health checks (jobs, queues, morning outputs, email feed)
export async function GET() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  try {
    return NextResponse.json({ checks: await checkHealth(sbAdmin()) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
