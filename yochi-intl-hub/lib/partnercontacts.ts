// Partner contacts (server only): the people at each partner who get our invoices
// and write to us, so chase emails and notices have someone to go to.
//  1. Xero (Yochi IP, org 15): the email on each partner's customer record = their invoice address
//  2. The Hub's email feed: people who write from that partner's domain
// New people are added as SUGGESTED contacts (approved = false) linked to the market;
// a person approves them in Decisions or on the Contacts page.
import { selectAll } from "./pages";
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";

type Db = ReturnType<typeof sbAdmin>;
const YOCHI_IP = 15;
const q = (s: string) => s.replace(/'/g, "''");
const GENERIC = /^(gmail|googlemail|outlook|hotmail|live|yahoo|icloud|me|bigpond|proton(mail)?)\./i;
const OURS = /(^|\.)yochi\.com\.au$/i;
// shared mailboxes are named after the customer, not the mailbox ("Yochi Asia Pte Ltd (accounts)")
const SHARED = /^(accounts?|finance|ap|ar|admin|info|gl|billing|payables|receivables|invoices?)$/i;
const domainOf = (e: string) => e.toLowerCase().split("@")[1] ?? "";
const nameFrom = (email: string, display?: string | null) =>
  display && !display.includes("@") ? display.replace(/["']/g, "").trim()
    : email.split("@")[0].replace(/[._-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export async function findPartnerContacts(db: Db) {
  const { data: markets } = await db.from("markets").select("id,code,name,partner_name,xero_contacts").neq("xero_contacts", "{}");
  const { data: existing } = await db.from("contacts").select("id,email");
  const known = new Set((existing ?? []).map((c) => (c.email ?? "").toLowerCase()).filter(Boolean));
  const since = new Date(Date.now() - 180 * 86400_000).toISOString();
  let added = 0;
  for (const m of markets ?? []) {
    const names = (m.xero_contacts as string[]).map((c) => `'${q(c)}'`).join(",");
    if (!names) continue;
    const xero = await lakeQuery<{ name: string; email: string }>(`
      select distinct name, lower(trim(emailaddress)) email from XeroContacts
      where XeroOrganisationId = ${YOCHI_IP} and name in (${names}) and coalesce(trim(emailaddress), '') <> ''`).catch(() => []);
    // the partner's own domains: from its Xero invoice address(es) and its approved contacts
    const { data: linked } = await db.from("contact_markets").select("contacts(email,approved,contact_type)").eq("market_id", m.id);
    const domains = new Set<string>([
      ...xero.map((x) => domainOf(x.email)),
      ...(linked ?? []).map((l) => l.contacts as unknown as { email: string | null; approved: boolean; contact_type: string })
        .filter((c) => c?.email && c.approved && c.contact_type === "partner").map((c) => domainOf(c.email as string)),
    ].filter((d) => d && !GENERIC.test(d) && !OURS.test(d)));

    const candidates = new Map<string, { name: string; role: string; note: string; last: string | null }>();
    for (const x of xero) candidates.set(x.email, { name: SHARED.test(x.email.split("@")[0]) ? `${x.name} (accounts)` : nameFrom(x.email),
      role: "Accounts - receives our invoices (Xero)", note: `Email on the Xero customer record "${x.name}" in Yochi IP.`, last: null });
    if (domains.size) {
      const mails = await selectAll<{ from_address: string; from_name: string | null; received_at: string }>((x, y) =>
        db.from("email_items").select("from_address,from_name,received_at").gte("received_at", since).not("from_address", "is", null).order("id").range(x, y));   // can pass 1,000 rows
      const bySender = new Map<string, { name: string | null; n: number; last: string }>();
      for (const e of mails) {
        const a = String(e.from_address).toLowerCase();
        if (!domains.has(domainOf(a))) continue;
        const cur = bySender.get(a) ?? { name: e.from_name, n: 0, last: e.received_at };
        cur.n++; if (e.received_at > cur.last) cur.last = e.received_at;
        bySender.set(a, cur);
      }
      for (const [a, s] of bySender) if (!candidates.has(a)) candidates.set(a, { name: nameFrom(a, s.name), role: "",
        note: `${s.n} email${s.n === 1 ? "" : "s"} to us in the last 6 months.`, last: s.last.slice(0, 10) });
    }
    for (const [email, c] of candidates) {
      if (known.has(email) || /no-?reply|donotreply|notification/i.test(email)) continue;
      const { data: ins } = await db.from("contacts").insert({ full_name: c.name.slice(0, 120), organisation: m.partner_name ?? m.name, role_title: c.role || null,
        contact_type: "partner", email, approved: false, last_contacted: c.last, notes: `Suggested for ${m.name}: ${c.note}` }).select("id").single();
      if (ins) { await db.from("contact_markets").insert({ contact_id: ins.id, market_id: m.id }); known.add(email); added++; }
    }
  }
  return added;
}
