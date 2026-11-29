import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideMerge } from "@/lib/contacttidy";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST {finding_id, decision: accept | keep}: merge a proposed duplicate contact, or keep both
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  try {
    return NextResponse.json({ ok: true, result: await decideMerge(sbAdmin(), String(b.finding_id), b.decision, auth.me.full_name ?? auth.me.email) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
