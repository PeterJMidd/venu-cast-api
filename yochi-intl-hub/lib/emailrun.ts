import { NextResponse } from "next/server";
import { scanEmailDrop } from "./emailscan";
import { sbAdmin } from "./supabase/server";
import { heartbeat } from "./health";

export async function runEmailScan(job: string) {
  const db = sbAdmin();
  const started = new Date().toISOString();
  try {
    const stats = await scanEmailDrop(db);
    console.log(`[${job}] done`, JSON.stringify(stats));
    if (job === "email") await heartbeat(db, "email", { ok: stats.errors === 0, error: stats.errors ? `${stats.errors} email(s) failed` : null, stats, started });
    if (stats.files > 0 || stats.errors > 0)
      await db.from("sync_log").insert({ job, started_at: started, finished_at: new Date().toISOString(), ok: stats.errors === 0, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    console.error(`[${job}] failed`, msg);
    if (job === "email") await heartbeat(db, "email", { ok: false, error: msg, started });
    await db.from("sync_log").insert({ job, started_at: started, finished_at: new Date().toISOString(), ok: false, error: msg });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
