import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { buildGroupReview, buildMarketReview } from "@/lib/review";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

// Build (or rebuild) a monthly review: { market: "<code>" | "GROUP", period: "YYYY-MM" }
export async function POST(req: Request) {
  const b = await req.json().catch(() => ({}));
  const group = b.market === "GROUP";
  const auth = await requireUser(group ? "admin" : "member");
  if ("error" in auth) return auth.error;
  const period = /^\d{4}-\d{2}$/.test(b.period ?? "") ? b.period : null;
  if (!period) return NextResponse.json({ error: "Choose a month" }, { status: 400 });
  try {
    if (group) return NextResponse.json({ ok: true, ...(await buildGroupReview(sbAdmin(), period, auth.me.id)) });
    const { data: m } = await sbServer().from("markets").select("id").eq("code", String(b.market ?? "")).maybeSingle();
    if (!m) return NextResponse.json({ error: "Market not found" }, { status: 404 });
    return NextResponse.json({ ok: true, ...(await buildMarketReview(sbAdmin(), m.id, period, auth.me.id)) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
