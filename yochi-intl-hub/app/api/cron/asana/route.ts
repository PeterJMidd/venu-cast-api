import { NextResponse } from "next/server";
import { cronOk } from "@/lib/auth";
import { runAsanaSync } from "@/lib/asana";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 300;
export const dynamic = "force-dynamic";

export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const db = sbAdmin();
  const { data: log } = await db.from("sync_log").insert({ job: "asana" }).select("id").single();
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
