import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sendAuthLink } from "@/lib/authmail";
import { sbAdmin } from "@/lib/supabase/server";

// Admin invites a person: a one-time link is emailed from the Yo-Chi mailbox;
// they choose a password and must enrol two-factor before seeing anything.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const email = String(b.email ?? "").trim().toLowerCase();
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return NextResponse.json({ error: "Enter a valid email" }, { status: 400 });
  const role = ["admin", "member", "viewer"].includes(b.role) ? b.role : "member";
  const meta = {
    app: "intl-hub",
    full_name: String(b.full_name ?? "").slice(0, 120) || null,
    organisation: String(b.organisation ?? "").slice(0, 120) || null,
    role,
    all_markets: b.all_markets !== false,
  };
  const site = process.env.NEXT_PUBLIC_SITE_URL ?? new URL(req.url).origin;
  const db = sbAdmin();
  try {
    await sendAuthLink(db, email, "invite", site, meta, auth.me.full_name ?? auth.me.email);
    return NextResponse.json({ ok: true });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    // already has an account: make sure the profile is active and send a reset link instead
    if (/already|registered|exists/i.test(msg)) {
      const { data: list } = await db.auth.admin.listUsers({ page: 1, perPage: 1000 });
      const u = list?.users.find((x) => x.email?.toLowerCase() === email);
      if (u) {
        await db.from("profiles").upsert({ id: u.id, email, full_name: meta.full_name, organisation: meta.organisation, role, all_markets: meta.all_markets, is_active: true });
        try {
          await sendAuthLink(db, email, "recovery", site, undefined, auth.me.full_name ?? auth.me.email, { reinvite: !u.last_sign_in_at });
        } catch (e2) {
          return NextResponse.json({ error: e2 instanceof Error ? e2.message : String(e2) }, { status: 500 });
        }
        return NextResponse.json({ ok: true, existing: true });
      }
    }
    return NextResponse.json({ error: msg }, { status: 400 });
  }
}

export const fetchCache = "force-no-store";
