import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { assessRisk } from "@/lib/riskradar";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// POST {ids?}: re-rate the given tasks now (or every task in the window that wasn't rated today)
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  try {
    const ids = Array.isArray(b.ids) ? b.ids.map(String).slice(0, 24) : undefined;
    return NextResponse.json({ ok: true, ...(await assessRisk(sbAdmin(), { ids, limit: ids ? 24 : 60 })) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
