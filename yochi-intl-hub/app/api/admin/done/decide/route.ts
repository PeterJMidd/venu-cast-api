import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideCompletion } from "@/lib/donedetect";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST {finding_id: <completion check id>, decision: accept | keep | reopen}
//  pending check: accept = mark the task done, keep = leave it open
//  check the Hub auto-closed: accept = confirm, keep/reopen = reopen the task
export async function POST(req: Request) {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep", "reopen"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  // members may only decide on tasks they can see (RLS on completion_checks follows the task)
  const { data: visible } = await sbServer().from("completion_checks").select("id").eq("id", String(b.finding_id)).maybeSingle();
  if (!visible) return NextResponse.json({ error: "Not found" }, { status: 404 });
  try {
    const result = await decideCompletion(sbAdmin(), String(b.finding_id), b.decision, { id: auth.me.id, name: auth.me.full_name ?? auth.me.email });
    return NextResponse.json({ ok: true, result });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
