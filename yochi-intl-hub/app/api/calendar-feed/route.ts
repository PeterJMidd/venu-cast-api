import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { hashToken, newToken } from "@/lib/icsfeed";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// POST {scope: mine | team}: create my private calendar link (replaces any earlier one for that scope).
//   The full link is returned once - only its hash is kept.
// DELETE {scope}: switch my link off.
export async function POST(req: Request) {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  if (!["mine", "team"].includes(b.scope)) return NextResponse.json({ error: "Bad scope" }, { status: 400 });
  const db = sbAdmin();
  await db.from("calendar_feeds").update({ revoked_at: new Date().toISOString() }).eq("user_id", auth.me.id).eq("scope", b.scope).is("revoked_at", null);
  const token = newToken();
  const { error } = await db.from("calendar_feeds").insert({ user_id: auth.me.id, scope: b.scope, token_hash: hashToken(token) });
  if (error) return NextResponse.json({ error: error.message }, { status: 400 });
  const site = (process.env.NEXT_PUBLIC_SITE_URL ?? new URL(req.url).origin).replace(/\/$/, "");
  return NextResponse.json({ ok: true, url: `${site}/api/calendar/${token}.ics` });
}

export async function DELETE(req: Request) {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  await sbAdmin().from("calendar_feeds").update({ revoked_at: new Date().toISOString() }).eq("user_id", auth.me.id).eq("scope", String(b.scope)).is("revoked_at", null);
  return NextResponse.json({ ok: true });
}
