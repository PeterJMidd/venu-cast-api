import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { followKeeper, mergeProposals, unmergeProposal } from "@/lib/proposalmerge";
import { decideProposals, triageProposals } from "@/lib/proposaltriage";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// POST {op: "merge"}                      fold repeated proposals together / into existing tasks now
//      {op: "unmerge", id}                put a merged / resolved proposal back in the queue
//      {op: "triage", ids?}               check whether proposals were dealt with in later email (flags only)
//      {op: "bulk", ids, decision}        approve | resolved | dismiss many at once
//      {op: "follow", id, action_id}      a kept proposal was approved: its folded-in emails join the new task
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  try {
    if (b.op === "merge") { const s = await mergeProposals(db); return NextResponse.json({ ok: true, into_proposal: s.into_proposal, into_task: s.into_task }); }
    if (b.op === "unmerge") { await unmergeProposal(db, String(b.id)); return NextResponse.json({ ok: true }); }
    if (b.op === "follow") return NextResponse.json({ ok: true, followed: await followKeeper(db, String(b.id), String(b.action_id)) });
    if (b.op === "triage") return NextResponse.json({ ok: true, ...(await triageProposals(db, { ids: Array.isArray(b.ids) ? b.ids.map(String).slice(0, 60) : undefined, limit: 60 })) });
    if (b.op === "bulk") {
      if (!["approve", "resolved", "dismiss"].includes(b.decision) || !Array.isArray(b.ids)) return NextResponse.json({ error: "Bad bulk request" }, { status: 400 });
      return NextResponse.json({ ok: true, ...(await decideProposals(db, b.ids.map(String).slice(0, 300), b.decision, { id: auth.me.id })) });
    }
    return NextResponse.json({ error: "Bad op" }, { status: 400 });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
