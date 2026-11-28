import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { findLateTerms } from "@/lib/lateinterest";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {market: "<code>" | "all"}: read the executed agreement(s) for the late-payment terms.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const { data: terms } = await db.from("fee_terms").select("market_id");
  const { data: markets } = await db.from("markets").select("id,code");
  const withFees = [...new Set((terms ?? []).map((t) => t.market_id as string))];
  const ids = b.market === "all" ? withFees : [markets?.find((m) => m.code === b.market)?.id].filter((x): x is string => !!x);
  if (!ids.length) return NextResponse.json({ error: "Market not found" }, { status: 404 });
  const { data: busy } = await db.from("late_payment_terms").select("market_id").eq("status", "searching").gte("searched_at", new Date(Date.now() - 15 * 60_000).toISOString());
  const todo = ids.filter((id) => !(busy ?? []).some((x) => x.market_id === id));
  waitUntil(Promise.all(todo.map((id) => findLateTerms(db, id))));
  return NextResponse.json({ ok: true, started: todo.length });
}
