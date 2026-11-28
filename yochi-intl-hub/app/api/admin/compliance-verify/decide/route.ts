import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideObligation } from "@/lib/obligationverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";

// Accept the verified rule/date for one finding (re-dates the calendar), or keep the Hub's.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  try {
    const result = await decideObligation(sbAdmin(), String(b.run_id), String(b.finding_id), b.decision, auth.me.full_name ?? auth.me.email, b.edit ?? {});
    return NextResponse.json({ ok: true, result });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
