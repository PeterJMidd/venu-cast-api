import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET ?market=<id|ALL>: relevant international emails per week (counts only - never content), for markets the
// signed-in person can see. Goes back to the start of the email history import (late May 2026).
export async function GET(req: Request) {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  const market = new URL(req.url).searchParams.get("market") ?? "ALL";
  const { data: p } = await db.from("profiles").select("role,all_markets").eq("id", auth.me.id).single();
  const seeAll = p?.role === "admin" || !!p?.all_markets;
  const allowed = seeAll ? null : new Set(((await db.from("market_access").select("market_id").eq("user_id", auth.me.id)).data ?? []).map((r) => r.market_id));
  if (market === "ALL" && !seeAll) return NextResponse.json({ error: "Not allowed" }, { status: 403 });
  if (market !== "ALL" && allowed && !allowed.has(market)) return NextResponse.json({ error: "Not allowed" }, { status: 403 });
  const weeks = new Map<string, number>();
  for (let from = 0; ; from += 1000) {
    let q = db.from("email_items").select("received_at").not("relevance", "is", null).not("received_at", "is", null).order("received_at").range(from, from + 999);
    if (market !== "ALL") q = q.eq("market_id", market);
    const { data, error } = await q;
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });
    for (const r of data ?? []) {
      const d = new Date(String(r.received_at).slice(0, 10) + "T00:00:00Z");
      d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
      const k = d.toISOString().slice(0, 10);
      weeks.set(k, (weeks.get(k) ?? 0) + 1);
    }
    if (!data || data.length < 1000) break;
  }
  return NextResponse.json({ weeks: [...weeks.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([week, n]) => ({ week, n })) });
}
