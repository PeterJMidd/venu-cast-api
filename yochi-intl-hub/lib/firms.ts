// Firms register refresh (server only, no AI): fees billed by each firm from
// Xero (every entity in the lake, AUD ex GST, since 1 Jan 2025) and how often
// we hear from them (emails in the Hub's email feed, matched on their domains).
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";
import { linkContacts } from "./contacttidy";

type Db = ReturnType<typeof sbAdmin>;
const q = (s: string) => s.replace(/'/g, "''");
// words that mark a line as international work
const INTL = "internation|intl|singapore|malaysia|thailand|bangkok|kuala lumpur|asia|texas|dallas|florida|miami|new york|williamsburg|broadway|california|usa|u\.s\.|uk |united kingdom|london|clapham|notting|hong kong|uae|dubai|gcc|spain|portugal|e-2|e-3|visa|ein|llc|withholding|franchis|re-bill|yochi ip";
const FOREIGN: Record<number, string> = { 8: "GBP", 11: "SGD" };   // entities whose books are not in AUD
const ENTITY: Record<number, string> = { 2: "Embrace the Chi", 14: "Embrace the Chi", 5: "Marroarchi", 16: "Marroarchi", 15: "Yochi IP", 3: "Yo-Chi Pty", 4: "Yochi Pty", 8: "I Love Yochi (UK)", 11: "Yochi Asia (SG)" };

export async function refreshFirms(db: Db) {
  const { data: firms } = await db.from("firms").select("id,name,xero_names,email_domains");
  const names = [...new Set((firms ?? []).flatMap((f) => f.xero_names ?? []))];
  const fees = names.length ? await lakeQuery<{ c: string; org: number; fy: string; intl: boolean; aud: number; n: number; lastd: string }>(`
    select "Contact" c, XeroOrganisationId org,
           (XeroOrganisationId in (8, 11, 15) or "Account Code" in ('73004','73005','73006','73009','73010','73011')
            or regexp_matches(lower(coalesce("Description",'')), '${INTL}')) intl,
           case when cast("Date" as date) >= date '2026-07-01' then 'FY27' when cast("Date" as date) >= date '2025-07-01' then 'FY26' else 'earlier' end fy,
           sum(try_cast("Net Amount" as double)) aud, count(distinct "Invoice Number") n, cast(max(cast("Date" as date)) as varchar) lastd
    from XeroAccountTransactionsMasterView
    where "Source" in ('Payable Invoice','Spend Money','Payable Credit Note') and "Contact" in (${names.map((n) => `'${q(n)}'`).join(",")})
      and cast("Date" as date) >= date '2025-01-01'
      and lower(coalesce("Account Type",'')) not in ('bank','current liability','liability','non-current liability') and coalesce("Account Code",'') not in ('800','820','830','610')
    group by 1,2,3,4`) : [];
  const since90 = new Date(Date.now() - 90 * 86400_000).toISOString();
  const since30 = new Date(Date.now() - 30 * 86400_000).toISOString();
  // every email, paged (a plain select stops at 1,000 rows - the history import made it ~3,000+)
  const mails: { from_address: string | null; received_at: string | null }[] = [];
  for (let from = 0; ; from += 1000) {
    const { data, error } = await db.from("email_items").select("from_address,received_at").order("id").range(from, from + 999);
    if (error) throw new Error(`firms email read: ${error.message}`);
    mails.push(...(data ?? []));
    if (!data || data.length < 1000) break;
  }
  // people with no firm yet are linked to the firm whose domain they use
  await linkContacts(db);
  const now = new Date().toISOString();
  let n = 0;
  for (const f of firms ?? []) {
    const all = fees.filter((r) => (f.xero_names ?? []).includes(r.c));
    const rows = all.filter((r) => !FOREIGN[r.org]);  // AUD totals: Australian entities only
    const sum = (fy?: string) => rows.filter((r) => !fy || r.fy === fy).reduce((a, r) => a + Number(r.aud), 0);
    const byEntity: Record<string, number> = {};
    for (const r of all) {
      const k = `${ENTITY[r.org] ?? `Org ${r.org}`} (${FOREIGN[r.org] ?? "AUD"})`;
      byEntity[k] = Math.round((byEntity[k] ?? 0) + Number(r.aud));
    }
    const doms = (f.email_domains ?? []).map((d: string) => d.toLowerCase());
    const mine = mails.filter((m) => doms.some((d: string) => (m.from_address ?? "").toLowerCase().endsWith(`@${d}`)));
    await db.from("firms").update({
      fees_intl: Math.round(rows.filter((r) => r.intl).reduce((a, r) => a + Number(r.aud), 0) * 100) / 100,
      fees_fy26: Math.round(sum("FY26") * 100) / 100, fees_fy27: Math.round(sum("FY27") * 100) / 100, fees_total: Math.round(sum() * 100) / 100,
      invoices: all.reduce((a, r) => a + Number(r.n), 0), last_invoice: all.map((r) => r.lastd).sort().pop() ?? null, fees_by_entity: byEntity,
      emails_30d: mine.filter((m) => (m.received_at ?? "") >= since30).length, emails_90d: mine.filter((m) => (m.received_at ?? "") >= since90).length,
      emails_total: mine.length, last_email: mine.map((m) => (m.received_at ?? "").slice(0, 10)).sort().pop() || null, refreshed_at: now,
    }).eq("id", f.id);
    n++;
  }
  // per person: emails in the last 90 days and the last time we heard from them
  const { data: people } = await db.from("contacts").select("id,email,last_contacted").not("email", "is", null);
  for (const p of people ?? []) {
    const mine = mails.filter((m) => (m.from_address ?? "").toLowerCase() === p.email!.toLowerCase());
    if (!mine.length) continue;
    const last = mine.map((m) => (m.received_at ?? "").slice(0, 10)).sort().pop()!;
    await db.from("contacts").update({ emails_90d: mine.filter((m) => (m.received_at ?? "") >= since90).length,
      last_contacted: !p.last_contacted || last > p.last_contacted ? last : p.last_contacted }).eq("id", p.id);
  }
  return n;
}
