import { NextResponse } from "next/server";
import { scanEmailDrop } from "./emailscan";
import { sbAdmin } from "./supabase/server";

export async function runEmailScan(job: string) {
  const db = sbAdmin();
  const started = new Date().toISOString();
  try {
    const stats = await scanEmailDrop(db);
    console.log(`[${job}] done`, JSON.stringify(stats));
    if (stats.files > 0 || stats.errors > 0)
      await db.from("sync_log").insert({ job, started_at: started, finished_at: new Date().toISOString(), ok: stats.errors === 0, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    console.error(`[${job}] failed`, msg);
    await db.from("sync_log").insert({ job, started_at: started, finished_at: new Date().toISOString(), ok: false, error: msg });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
