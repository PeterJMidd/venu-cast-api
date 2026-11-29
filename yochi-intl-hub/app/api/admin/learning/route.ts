import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";
import { learningTrend, runLearning } from "@/lib/learning";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// GET: weekly acceptance of the Hub's output (is it getting smarter?)
export async function GET() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  return NextResponse.json({ trend: await learningTrend(sbAdmin()) });
}

// POST: run the learning loop now (it also runs every morning before plans are refreshed)
export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  try {
    return NextResponse.json({ ok: true, ...(await runLearning(sbAdmin())) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
