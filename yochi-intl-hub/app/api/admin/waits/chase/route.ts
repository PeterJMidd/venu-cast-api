import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { chaseWaits } from "@/lib/waits";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 120;

// POST {id}: prepare a chase draft for this wait now (a draft only - the person sends it from Outlook)
export async function POST(req: Request) {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  const { id } = await req.json().catch(() => ({}));
  const { data: visible } = await sbServer().from("waits").select("id,party_type,party_email").eq("id", String(id)).maybeSingle();
  if (!visible) return NextResponse.json({ error: "Not found" }, { status: 404 });
  if (visible.party_type !== "external") return NextResponse.json({ error: "Only external parties get chase emails" }, { status: 400 });
  const r = await chaseWaits(sbAdmin(), { id: String(id) });
  return r.drafts ? NextResponse.json({ ok: true }) : NextResponse.json({ error: "Could not prepare the draft" }, { status: 500 });
}
