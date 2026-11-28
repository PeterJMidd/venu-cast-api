import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { refreshFirms } from "@/lib/firms";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

// Refresh fees and email frequency for every firm now.
export async function POST() {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  try {
    return NextResponse.json({ ok: true, firms: await refreshFirms(sbAdmin()) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
