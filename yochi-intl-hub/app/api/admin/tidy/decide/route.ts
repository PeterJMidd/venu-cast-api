import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideTidyUp } from "@/lib/hygiene";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST {finding_id, decision: accept | keep}: apply a proposed tidy-up (merge, re-file, stream, date, owner) or leave the task as it is
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  try {
    return NextResponse.json({ ok: true, result: await decideTidyUp(sbAdmin(), String(b.finding_id), b.decision, { id: auth.me.id, name: auth.me.full_name ?? auth.me.email }) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
