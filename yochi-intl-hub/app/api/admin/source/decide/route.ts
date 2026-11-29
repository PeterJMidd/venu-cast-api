import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { decideSource } from "@/lib/sourcesync";
import { verifyFees } from "@/lib/feeverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {run_id: <review id>, finding_id, decision}: accept or set aside an update proposed from a SharePoint document.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  const db = sbAdmin();
  try {
    const r = await decideSource(db, String(b.run_id), String(b.finding_id), b.decision, { id: auth.me.id, name: auth.me.full_name ?? auth.me.email });
    if (r.feeRunId) waitUntil(verifyFees(db, r.feeRunId));
    return NextResponse.json({ ok: true, result: r.result });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
