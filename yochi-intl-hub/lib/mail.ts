// Microsoft Graph sendMail (same app registration TaskHub uses).
// EMAIL_ENABLED must be "true" to send; EMAIL_OVERRIDE_TO redirects every
// email to one address while testing.
let token: { value: string; exp: number } | null = null;

export async function graphToken() {
  if (token && token.exp > Date.now() + 60_000) return token.value;
  const body = new URLSearchParams({
    client_id: process.env.GRAPH_CLIENT_ID ?? "",
    client_secret: process.env.GRAPH_CLIENT_SECRET ?? "",
    scope: "https://graph.microsoft.com/.default",
    grant_type: "client_credentials",
  });
  const r = await fetch(`https://login.microsoftonline.com/${process.env.GRAPH_TENANT_ID}/oauth2/v2.0/token`, { method: "POST", body });
  const j = await r.json();
  if (!r.ok) throw new Error(`Graph token: ${j.error_description ?? r.status}`);
  token = { value: j.access_token, exp: Date.now() + j.expires_in * 1000 };
  return token.value;
}

export const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

// opts.auth = sign-in emails (invites, resets): always sent to the real
// recipient, regardless of EMAIL_ENABLED / EMAIL_OVERRIDE_TO.
export async function sendMail(to: string, subject: string, html: string, opts: { auth?: boolean } = {}): Promise<"sent" | "disabled"> {
  if (!opts.auth && process.env.EMAIL_ENABLED !== "true") return "disabled";
  if (!process.env.GRAPH_CLIENT_ID || !process.env.GRAPH_CLIENT_SECRET || !process.env.GRAPH_TENANT_ID)
    throw new Error("Email is not configured (GRAPH_* settings missing)");
  const sender = process.env.MAIL_SENDER ?? "peterm@yochi.com.au";
  // EMAIL_OVERRIDE_TO = an address while testing; "off" (or empty) = real recipients
  const raw = (process.env.EMAIL_OVERRIDE_TO ?? "").trim();
  const override = opts.auth || !raw || raw.toLowerCase() === "off" ? "" : raw;
  const recipient = override || to;
  const r = await fetch(`https://graph.microsoft.com/v1.0/users/${encodeURIComponent(sender)}/sendMail`, {
    method: "POST",
    headers: { authorization: `Bearer ${await graphToken()}`, "content-type": "application/json" },
    body: JSON.stringify({
      message: {
        subject: override ? `[to ${to}] ${subject}` : subject,
        body: { contentType: "HTML", content: html },
        toRecipients: [{ emailAddress: { address: recipient } }],
      },
      saveToSentItems: false,
    }),
  });
  if (!r.ok) throw new Error(`sendMail ${r.status}: ${(await r.text()).slice(0, 200)}`);
  return "sent";
}

const site = () => process.env.NEXT_PUBLIC_SITE_URL ?? "";

// Emails carry titles and dates only, never document contents; every link
// goes back through the two-factor login.
export function wrap(title: string, inner: string) {
  return `<div style="font-family:Segoe UI,Arial,sans-serif;max-width:640px;color:#111">
  <div style="font-size:18px;font-weight:700;color:#1d683d;margin-bottom:4px">Yo-Chi International Hub</div>
  <div style="font-size:15px;font-weight:600;margin-bottom:12px">${esc(title)}</div>
  ${inner}
  <p style="margin-top:20px;font-size:11px;color:#888">Open the Hub: <a href="${site()}">${site()}</a>. You can turn this email off in the Hub under Admin.</p>
</div>`;
}

export function actionRow(a: { id: string; title: string; due_date: string | null; market?: string }, late = false) {
  const due = a.due_date ? new Date(a.due_date + "T00:00:00").toLocaleDateString("en-AU", { day: "numeric", month: "short" }) : "no date";
  return `<tr><td style="padding:4px 8px 4px 0;${late ? "color:#c00;font-weight:600" : "color:#555"};white-space:nowrap;font-size:12px">${due}</td>
  <td style="padding:4px 0;font-size:13px"><a href="${site()}/actions?action=${a.id}" style="color:#111">${esc(a.title)}</a>
  ${a.market ? `<span style="color:#888;font-size:11px"> · ${esc(a.market)}</span>` : ""}</td></tr>`;
}
