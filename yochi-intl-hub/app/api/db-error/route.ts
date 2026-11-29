import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { cleanReport, firstInWindow, saveError } from "@/lib/dberrors";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST: a page reports one of its database calls that failed (lib/supabase/client.ts). Signed-in Hub users only; the
// report is reduced to plain bounded fields (table, kind of call, status, the database's message, the page path),
// and each person can add at most one row per kind of failure per 10 minutes and 30 an hour.
const perHour = new Map<string, number[]>();

export async function POST(req: Request) {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const r = cleanReport(await req.json().catch(() => null));
  if (!r) return NextResponse.json({ error: "Not a database error report" }, { status: 400 });
  const me = auth.me.id, now = Date.now();
  const hits = (perHour.get(me) ?? []).filter((t) => now - t < 3600_000);
  if (hits.length >= 30 || !firstInWindow(`browser ${me} ${r.method} ${r.target} ${r.code} ${r.message}`, now)) return NextResponse.json({ ok: true, recorded: false });
  perHour.set(me, [...hits, now]);
  await saveError({ ...r, source: "browser", user_id: me }, process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!);
  return NextResponse.json({ ok: true, recorded: true });
}
