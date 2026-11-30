// Read-only: does finance@-only mail reach the Hub, and does mail to both mailboxes get processed twice?
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
async function main() {
  const db = sbAdmin();
  const since = new Date(Date.now() - 21 * 864e5).toISOString();
  const rows = await selectAll<{ id: string; mailbox: string; from_address: string; subject: string; received_at: string; relevance: number; snippet: string }>((a, b) =>
    db.from("email_items").select("id,mailbox,from_address,subject,received_at,relevance,snippet").gte("received_at", since).order("id").range(a, b) as never);
  console.log("emails 21d:", rows.length, "by mailbox:", JSON.stringify(rows.reduce((m, r) => ({ ...m, [r.mailbox]: (m[r.mailbox] ?? 0) + 1 }), {} as Record<string, number>)));
  const key = (r: typeof rows[0]) => `${r.from_address}|${r.subject}|${(r.received_at ?? "").slice(0, 16)}`;
  const by = new Map<string, typeof rows>();
  for (const r of rows) by.set(key(r), [...(by.get(key(r)) ?? []), r]);
  const dups = [...by.values()].filter((g) => g.length > 1);
  console.log("same email processed more than once:", dups.length, "relevant ones:", dups.filter((g) => g.some((r) => r.relevance > 0)).length);
  for (const g of dups.slice(0, 5)) console.log("  ", g.length, "x", g[0].from_address, "|", g[0].subject.slice(0, 60));
  const internal = rows.filter((r) => /@yochi\.com\.au$/.test(r.from_address) && r.relevance > 0);
  console.log("relevant from Yo-Chi staff:", internal.length, JSON.stringify([...new Set(internal.map((r) => r.from_address))]));
}
main().catch((e) => { console.error(e); process.exit(1); });
