import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { generateBriefing } from "@/lib/briefing";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  try {
    return NextResponse.json({ ok: true, ...(await generateBriefing(sbAdmin())) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
