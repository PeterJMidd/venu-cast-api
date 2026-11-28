import { NextResponse } from "next/server";
import { sendAuthLink } from "@/lib/authmail";
import { sbAdmin } from "@/lib/supabase/server";

// Forgot password. Always answers the same way so it can't be used to test
// which addresses have access; only active Hub users get an email.
const recent = new Map<string, number>();

export async function POST(req: Request) {
  const b = await req.json().catch(() => ({}));
  const email = String(b.email ?? "").trim().toLowerCase();
  const reply = NextResponse.json({ ok: true });
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return reply;
  const last = recent.get(email) ?? 0;
  if (Date.now() - last < 60_000) return reply; // one per minute per address (per instance)
  recent.set(email, Date.now());
  try {
    const db = sbAdmin();
    const { data: p } = await db.from("profiles").select("id").eq("email", email).eq("is_active", true).maybeSingle();
    if (p) await sendAuthLink(db, email, "recovery", process.env.NEXT_PUBLIC_SITE_URL ?? new URL(req.url).origin);
  } catch (e) {
    console.error("reset", e);
  }
  return reply;
}

export const fetchCache = "force-no-store";
