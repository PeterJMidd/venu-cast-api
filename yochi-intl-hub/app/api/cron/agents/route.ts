import { NextResponse } from "next/server";
import { cronOk } from "@/lib/auth";
import { processQueue } from "@/lib/agentqueue";
import { processKnowledgeQueue } from "@/lib/knowledgegen";
import { processObligationQueue } from "@/lib/obligationverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 800;

// Works through queued agent runs, a few at a time.
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const db = sbAdmin();
  // playbook jobs stuck running for 20+ minutes were cut off: queue them again
  const stale = new Date(Date.now() - 20 * 60_000).toISOString();
  await db.from("knowledge_jobs").update({ status: "queued" }).eq("status", "running").lt("started_at", stale).lt("attempts", 2);
  await db.from("knowledge_jobs").update({ status: "failed", error: "Timed out twice", finished_at: new Date().toISOString() }).eq("status", "running").lt("started_at", stale).gte("attempts", 2);
  // compliance-date checks cut off the same way: queue again (once)
  await db.from("obligation_verifications").update({ status: "failed", error: "Timed out", finished_at: new Date().toISOString() })
    .eq("status", "running").lt("started_at", stale);
  const [n, k, v] = await Promise.all([processQueue(db), processKnowledgeQueue(db), processObligationQueue(db)]);
  return NextResponse.json({ ok: true, ran: n, playbooks: k, compliance_checks: v });
}
