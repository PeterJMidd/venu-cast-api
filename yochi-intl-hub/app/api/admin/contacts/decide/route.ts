import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";

// POST {finding_id: <contact id>, decision: "accept" | "keep"}: approve a suggested contact, or remove it.
// (Same shape as the other Decisions endpoints.)
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const id = String(b.finding_id ?? "");
  const { data: c } = await db.from("contacts").select("id,approved").eq("id", id).maybeSingle();
  if (!c) return NextResponse.json({ error: "Contact not found" }, { status: 404 });
  if (c.approved) return NextResponse.json({ error: "Already approved" }, { status: 400 });
  if (b.decision === "accept") {
    await db.from("contacts").update({ approved: true, updated_at: new Date().toISOString() }).eq("id", id);
    return NextResponse.json({ ok: true, result: "approved" });
  }
  await db.from("contacts").delete().eq("id", id);
  return NextResponse.json({ ok: true, result: "removed" });
}
