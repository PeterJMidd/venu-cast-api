// Sends Hub invitations (EMAILS=a@x,b@y). New people get the invite; people with an account who never signed in get a
// fresh set-password link worded as the invitation; people who have signed in are skipped. Role: ROLE (default member).
import { sbAdmin } from "../lib/supabase/server";
import { sendAuthLink } from "../lib/authmail";
const SITE = "https://yochi-intl-hub.vercel.app";
const NAMES: Record<string, string> = { "stephr@yochi.com.au": "Stephanie Rittenberg" };
async function main() {
  const db = sbAdmin();
  const emails = (process.env.EMAILS ?? "").split(",").map((e) => e.trim().toLowerCase()).filter(Boolean);
  const { data: list } = await db.auth.admin.listUsers({ page: 1, perPage: 1000 });
  for (const email of emails) {
    const u = list?.users.find((x) => x.email?.toLowerCase() === email);
    try {
      if (!u) { await sendAuthLink(db, email, "invite", SITE, { app: "intl-hub", full_name: NAMES[email] ?? null, organisation: "Yo-Chi", role: process.env.ROLE ?? "member", all_markets: true }, "Peter Middleton"); console.log(email, "invited (new)"); }
      else if (!u.last_sign_in_at) { await sendAuthLink(db, email, "recovery", SITE, undefined, "Peter Middleton", { reinvite: true }); console.log(email, "re-invited (account existed, never signed in)"); }
      else console.log(email, "skipped: already signs in");
    } catch (e) { console.log(email, "FAILED", e instanceof Error ? e.message : e); }
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
