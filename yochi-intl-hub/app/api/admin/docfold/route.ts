import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { foldFindings, unfoldFinding } from "@/lib/docfold";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 800;

// POST {op: "fold"}                          fold repeated document findings, and ones the Hub already covers
//      {op: "unfold", review_id, finding_id} put a folded finding back in Decisions
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  try {
    if (b.op === "fold") { const s = await foldFindings(db); return NextResponse.json({ ok: true, into_finding: s.into_finding, into_hub: s.into_hub }); }
    if (b.op === "unfold") { await unfoldFinding(db, String(b.review_id), String(b.finding_id)); return NextResponse.json({ ok: true }); }
    return NextResponse.json({ error: "Bad op" }, { status: 400 });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
