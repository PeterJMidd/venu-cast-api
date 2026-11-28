import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { computeInterest } from "@/lib/lateinterest";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";

// POST {market_id, rate_pct?, compounding?, royalty_due_day?, reject?}: confirm the late-payment
// terms (with any corrections) so interest is calculated, or set them aside.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const who = auth.me.full_name ?? auth.me.email;
  const rate = b.rate_pct === "" || b.rate_pct == null ? null : Number(b.rate_pct);
  const day = b.royalty_due_day === "" || b.royalty_due_day == null ? null : Number(b.royalty_due_day);
  if (rate != null && !(rate >= 0 && rate < 100)) return NextResponse.json({ error: "Rate must be a yearly percentage" }, { status: 400 });
  if (day != null && !(day >= 1 && day <= 31)) return NextResponse.json({ error: "Due day must be 1-31" }, { status: 400 });
  if (b.compounding != null && !["simple", "monthly", "daily"].includes(b.compounding)) return NextResponse.json({ error: "Bad compounding" }, { status: 400 });
  const row = b.reject ? { status: "none_found", confirmed_by: who, confirmed_at: new Date().toISOString() }
    : { status: "confirmed", rate_pct: rate, royalty_due_day: day, compounding: b.compounding ?? "simple", confirmed_by: who, confirmed_at: new Date().toISOString() };
  const { error } = await db.from("late_payment_terms").update(row).eq("market_id", String(b.market_id));
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  await computeInterest(db);
  return NextResponse.json({ ok: true });
}
