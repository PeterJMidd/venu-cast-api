import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { runRecharges } from "@/lib/recharges";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

// Run the recharges check now.
export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  try {
    const stats = await runRecharges(db);
    await db.from("sync_log").insert({ job: "recharges check (manual)", finished_at: new Date().toISOString(), ok: true, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}
