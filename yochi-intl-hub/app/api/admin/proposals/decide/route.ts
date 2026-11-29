import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { decideProposals } from "@/lib/proposaltriage";
import { recordOutcome } from "@/lib/recoutcome";
import { proposalRec } from "@/lib/decisions-rec";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST {finding_id, decision: accept | keep} from Decisions / review mode:
//   accept = create the task as suggested; keep = "already dealt with" when the stale check found the evidence, else dismiss
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["accept", "keep"].includes(b.decision)) return NextResponse.json({ error: "Bad decision" }, { status: 400 });
  const db = sbAdmin();
  const id = String(b.finding_id);
  const { data: p } = await db.from("proposals").select("id,title,market_id,status,triage,triage_note,triage_email_id").eq("id", id).maybeSingle();
  if (!p) return NextResponse.json({ error: "Not found" }, { status: 404 });
  if (p.status !== "pending") return NextResponse.json({ error: "Already decided" }, { status: 400 });
  const mode = b.decision === "accept" ? "approve" : p.triage === "resolved" ? "resolved" : "dismiss";
  try {
    const r = await decideProposals(db, [id], mode, { id: auth.me.id });
    if (!r.done) throw new Error("Could not decide it");
    await recordOutcome(db, { source: "proposal", item_ref: id, market_id: p.market_id, title: p.title, rec: proposalRec(p), decision: b.decision, who: auth.me.full_name ?? auth.me.email });
    return NextResponse.json({ ok: true, result: mode === "approve" ? "task created" : mode === "resolved" ? "already dealt with" : "dismissed" });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
