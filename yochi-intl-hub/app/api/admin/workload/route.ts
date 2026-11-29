import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { proposeOwners, proposeRebalance } from "@/lib/workload";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

// POST {op: "propose"}                       suggest moves for anyone over capacity (to Decisions)
//      {op: "capacity", id, value}           set a team member's weekly capacity (null = not on the delivery team)
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  try {
    if (b.op === "propose") { const r = await proposeRebalance(db); const o = await proposeOwners(db); return NextResponse.json({ ok: true, ...r, proposed: r.proposed + o.proposed }); }
    if (b.op === "capacity") {
      const v = b.value === null || b.value === "" ? null : Math.max(0, Math.min(50, Math.round(Number(b.value))));
      if (v !== null && Number.isNaN(v)) return NextResponse.json({ error: "Bad capacity" }, { status: 400 });
      const { error } = await db.from("profiles").update({ weekly_capacity: v }).eq("id", String(b.id));
      if (error) throw new Error(error.message);
      return NextResponse.json({ ok: true });
    }
    return NextResponse.json({ error: "Bad op" }, { status: 400 });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 400 });
  }
}
