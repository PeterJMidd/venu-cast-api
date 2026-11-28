import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { buildPack } from "@/lib/pnl";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

// Build (or rebuild) a market's monthly P&L meeting pack.
export async function POST(req: Request) {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const { data: m } = await sbServer().from("markets").select("id").eq("code", String(b.market ?? "")).maybeSingle();
  if (!m) return NextResponse.json({ error: "Market not found" }, { status: 404 });
  const period = /^\d{4}-\d{2}$/.test(b.period ?? "") ? b.period : null;
  if (!period) return NextResponse.json({ error: "Choose a month" }, { status: 400 });
  try {
    const out = await buildPack(sbAdmin(), m.id, period, auth.me.id, b.commentary !== false);
    return NextResponse.json({ ok: true, ...out });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
