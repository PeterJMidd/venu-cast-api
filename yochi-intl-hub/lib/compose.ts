// "Open in Outlook" for a Hub draft. Outlook on the web takes the message in the link (deeplink/compose), but when the
// person has to sign in first, Microsoft's sign-in rejects a long link (AADSTS90015 "Requested query string is too long").
// So: the full body always goes on the clipboard, and a long body is left out of the link - the message opens with
// To / Cc / Subject filled and a one-line prompt to paste. The Hub never sends email; the person does.
export type ComposeDraft = { to_addresses: string | null; cc_addresses: string | null; subject: string; body: string };

const MAX_URL = 1500;   // keeps the link well inside what the sign-in redirect accepts once it is re-encoded
const PASTE = "Paste the draft here (Ctrl+V) - the Hub copied it to your clipboard.";

export function composeUrl(d: ComposeDraft, body: string = d.body): string {
  return "https://outlook.office.com/mail/deeplink/compose?" + new URLSearchParams({
    ...(d.to_addresses ? { to: d.to_addresses } : {}), ...(d.cc_addresses ? { cc: d.cc_addresses } : {}), subject: d.subject, body,
  }).toString().replace(/\+/g, "%20");
}

/** The link to open: the full message when it is short enough, otherwise without the body (it is on the clipboard). */
export function composeLink(d: ComposeDraft): { url: string; pasted: boolean } {
  const full = composeUrl(d);
  return full.length <= MAX_URL ? { url: full, pasted: false } : { url: composeUrl(d, PASTE), pasted: true };
}

/** Click handler for the link: copy the full body first (a user gesture, so the clipboard write is allowed). */
export function copyDraftBody(d: ComposeDraft): void {
  try { void navigator.clipboard?.writeText(d.body); } catch { /* the link still opens */ }
}
