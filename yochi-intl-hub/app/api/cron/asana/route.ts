import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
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
    await heartbeat(db, "asana", { ok: stats.errors === 0, error: stats.errors ? `${stats.errors} task(s) failed to sync` : null, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: false, error: msg }).eq("id", log!.id);
    await heartbeat(db, "asana", { ok: false, error: msg });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
