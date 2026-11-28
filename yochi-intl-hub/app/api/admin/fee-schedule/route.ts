import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideSchedule } from "@/lib/feeschedule";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";

// Link invoices to an agreement fee, or mark it not due yet / waived / not applicable.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  try {
    await decideSchedule(sbAdmin(), String(b.id), { linked: Array.isArray(b.linked) ? b.linked : undefined, state: b.state, note: b.note },
      auth.me.full_name ?? auth.me.email);
    return NextResponse.json({ ok: true });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
