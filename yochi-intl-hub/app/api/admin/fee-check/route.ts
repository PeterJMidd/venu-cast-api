import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { runFeeCheck } from "@/lib/feecheck";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  try {
    const stats = await runFeeCheck(db);
    await db.from("sync_log").insert({ job: "fee check (manual)", finished_at: new Date().toISOString(), ok: true, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await db.from("sync_log").insert({ job: "fee check (manual)", finished_at: new Date().toISOString(), ok: false, error: msg });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
