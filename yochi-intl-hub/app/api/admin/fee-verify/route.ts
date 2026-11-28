import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { verifyFees } from "@/lib/feeverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// Start verifying a market's fee terms against its executed agreement.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const { data: m } = await db.from("markets").select("id").eq("code", String(b.market ?? "")).maybeSingle();
  if (!m) return NextResponse.json({ error: "Market not found" }, { status: 404 });
  const { data: busy } = await db.from("fee_verifications").select("id").eq("market_id", m.id).eq("status", "running")
    .gte("created_at", new Date(Date.now() - 15 * 60_000).toISOString()).limit(1);
  if (busy?.length) return NextResponse.json({ error: "Already checking this market" }, { status: 409 });
  const { data: run, error } = await db.from("fee_verifications").insert({ market_id: m.id, created_by: auth.me.id }).select("id").single();
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  waitUntil(verifyFees(db, run.id));
  return NextResponse.json({ ok: true, run_id: run.id });
}
