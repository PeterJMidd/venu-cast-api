import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { findCertificates } from "@/lib/whtfind";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// Start a search for withholding tax certificates.
export async function POST() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  const { data: busy } = await db.from("wht_searches").select("id").eq("status", "running")
    .gte("created_at", new Date(Date.now() - 15 * 60_000).toISOString()).limit(1);
  if (busy?.length) return NextResponse.json({ error: "A search is already running" }, { status: 409 });
  const { data: run, error } = await db.from("wht_searches").insert({ created_by: auth.me.id }).select("id").single();
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  waitUntil(findCertificates(db, run.id));
  return NextResponse.json({ ok: true, id: run.id });
}
