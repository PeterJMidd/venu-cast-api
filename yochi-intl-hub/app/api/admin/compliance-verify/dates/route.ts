import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { fillDates } from "@/lib/obligationverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {run_id}: research due dates for the run's findings that have none (a few minutes).
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const { data: run } = await db.from("obligation_verifications").select("id,status").eq("id", String(b.run_id ?? "")).maybeSingle();
  if (!run || run.status !== "done") return NextResponse.json({ error: "Check not found or not finished" }, { status: 404 });
  waitUntil(fillDates(db, run.id).catch((e) => console.error("[dates]", e instanceof Error ? e.message : e)));
  return NextResponse.json({ ok: true });
}
