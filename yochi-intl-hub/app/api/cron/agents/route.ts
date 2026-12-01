import { aiPaused } from "@/lib/ai";
import { NextResponse } from "next/server";
import { heartbeat, nestedErrors } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { processQueue } from "@/lib/agentqueue";
import { processKnowledgeQueue } from "@/lib/knowledgegen";
import { processObligationQueue } from "@/lib/obligationverify";
import { processSourceQueue } from "@/lib/sourcesync";
import { processAuditQueue } from "@/lib/auditchecklist";
import { sbAdmin } from "@/lib/supabase/server";
import { detectDone } from "@/lib/donedetect";
import { assessRisk } from "@/lib/riskradar";
import { snapshotMetrics } from "@/lib/metrics";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 800;

// Works through queued agent runs, a few at a time.
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  if (await aiPaused()) return NextResponse.json({ ok: true, paused: "The Hub's AI is paused to save API spend" });
  const db = sbAdmin();
  const started = new Date().toISOString();
  try {
    const result = await run(db);
    const errs = nestedErrors(result);
    await heartbeat(db, "agents", { ok: errs.length === 0, error: errs.join(" | ") || null, stats: result, started });
    return NextResponse.json({ ok: true, ...result });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await heartbeat(db, "agents", { ok: false, error: msg, started });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}

async function run(db: ReturnType<typeof sbAdmin>) {
  // playbook jobs stuck running for 20+ minutes were cut off: queue them again
  const stale = new Date(Date.now() - 20 * 60_000).toISOString();
  await db.from("knowledge_jobs").update({ status: "queued" }).eq("status", "running").lt("started_at", stale).lt("attempts", 2);
  await db.from("knowledge_jobs").update({ status: "failed", error: "Timed out twice", finished_at: new Date().toISOString() }).eq("status", "running").lt("started_at", stale).gte("attempts", 2);
  // compliance-date checks cut off the same way: queue again (once)
  await db.from("obligation_verifications").update({ status: "failed", error: "Timed out", finished_at: new Date().toISOString() })
    .eq("status", "running").lt("started_at", stale);
  // documents stuck "reviewing" for 20+ minutes were cut off: try again
  await db.from("source_files").update({ review_status: "changed" }).in("review_status", ["queued", "reviewing"]).lt("reviewed_at", stale);
  const [n, k, v, d, au] = await Promise.all([processQueue(db), processKnowledgeQueue(db), processObligationQueue(db), processSourceQueue(db, 3).catch(() => 0),
    processAuditQueue(db).catch((e) => ({ error: String(e) }))]);
  // every half hour: tasks with new evidence -> done? (closes the clear ones, asks about the rest)
  const done = new Date().getUTCMinutes() % 30 < 5 ? await detectDone(db, { limit: 16 }).catch((e) => ({ error: String(e) })) : null;
  // from 5am Melbourne: rate the delivery risk of tasks due in the next three weeks, 24 a tick, each once a day
  // (all rated before the 7am update; later ticks only pick up tasks not yet rated today)
  const hour = Number(new Date().toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "numeric", hour12: false }));
  const risk = hour >= 5 ? await assessRisk(db, { limit: 24 }).catch((e) => ({ error: String(e) })) : null;
  // hourly: today's snapshot of the key numbers (Trends page, week-on-week in the 7am update)
  const metrics = new Date().getUTCMinutes() < 5 ? await snapshotMetrics(db).catch((e) => ({ error: String(e) })) : null;
  return { ran: n, playbooks: k, compliance_checks: v, documents: d, audit_checklists: au, done, risk, metrics };
}
