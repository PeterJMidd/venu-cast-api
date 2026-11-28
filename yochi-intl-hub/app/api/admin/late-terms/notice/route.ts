import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { draftNotice } from "@/lib/lateinterest";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";

// POST {invoice_number}: a chase task with an email draft to the partner. Nothing is sent.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  try {
    return NextResponse.json({ ok: true, ...(await draftNotice(sbAdmin(), String(b.invoice_number), auth.me)) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
