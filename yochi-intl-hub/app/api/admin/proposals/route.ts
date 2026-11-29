import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { followKeeper, mergeProposals, unmergeProposal } from "@/lib/proposalmerge";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// POST {op: "merge"}                      fold repeated proposals together / into existing tasks now
//      {op: "unmerge", id}                put a merged proposal back in the queue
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
    return NextResponse.json({ error: "Bad op" }, { status: 400 });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
