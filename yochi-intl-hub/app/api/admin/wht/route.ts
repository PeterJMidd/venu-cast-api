import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { runWht, updateWht } from "@/lib/wht";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 120;

// POST {} refreshes the register from Xero; POST {credit_note, ...} records a certificate / claim.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  try {
    if (b.credit_note) await updateWht(db, String(b.credit_note), b, auth.me.full_name ?? auth.me.email);
    else return NextResponse.json({ ok: true, stats: await runWht(db) });
    return NextResponse.json({ ok: true });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
