// Invite + password-reset emails sent through Microsoft Graph instead of
// Supabase's built-in mailer (which only delivers to Supabase team members).
// The link carries a one-time token hash that /auth/confirm verifies.
import type { sbAdmin } from "./supabase/server";
import { esc, sendMail } from "./mail";

type Db = ReturnType<typeof sbAdmin>;

export async function sendAuthLink(
  db: Db, email: string, type: "invite" | "recovery", site: string, meta?: Record<string, unknown>, invitedBy?: string,
  opts: { reinvite?: boolean } = {},   // an account that exists but never signed in: a set-password link, worded as the invitation
) {
  const { data, error } = await db.auth.admin.generateLink(
    type === "invite"
      ? { type: "invite", email, options: { data: meta, redirectTo: `${site}/login` } }
      : { type: "recovery", email, options: { redirectTo: `${site}/login` } },
  );
  if (error) throw error;
  const hash = data.properties?.hashed_token;
  if (!hash) throw new Error("No link token returned");
  const url = `${site}/auth/confirm?token_hash=${encodeURIComponent(hash)}&type=${type}`;
  const asInvite = type === "invite" || opts.reinvite;
  const html = asInvite
    ? `<div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px">
        <h2 style="color:#1d683d">You're invited to the Yo-Chi International Hub</h2>
        <p>${invitedBy ? `${esc(invitedBy)} has` : "You have been"} given you access to the Hub: status, actions, calendar, documents and knowledge for Yo-Chi's international markets.</p>
        <p><a href="${url}" style="display:inline-block;background:#23824a;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:600">Accept and choose a password</a></p>
        <p style="font-size:13px;color:#555">Next you'll set up two-factor sign-in with an authenticator app (Microsoft Authenticator, Google Authenticator or 1Password). The link works once and expires 24 hours after this email was sent. If it has expired, open <a href="${site}/login">the sign-in page</a>, enter this email address and choose "Forgot password?" for a new one.</p></div>`
    : `<div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px">
        <h2 style="color:#1d683d">Reset your International Hub password</h2>
        <p><a href="${url}" style="display:inline-block;background:#23824a;color:#fff;padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:600">Choose a new password</a></p>
        <p style="font-size:13px;color:#555">If you didn't ask for this, ignore this email. The link works once.</p></div>`;
  await sendMail(email, asInvite ? "Your invitation to the Yo-Chi International Hub" : "Reset your International Hub password", html, { auth: true });
  return data.user?.id;
}
