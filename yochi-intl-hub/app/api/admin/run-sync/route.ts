import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { runAsanaSync } from "@/lib/asana";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;

export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  const { data: log } = await db.from("sync_log").insert({ job: "asana (manual)" }).select("id").single();
  try {
    const stats = await runAsanaSync(db);
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: stats.errors === 0, stats }).eq("id", log!.id);
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: false, error: msg }).eq("id", log!.id);
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
