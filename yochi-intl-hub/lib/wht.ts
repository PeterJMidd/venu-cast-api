// Withholding tax register (server only, no AI). Every credit note Yochi IP
// posts to 835 Withholding Tax Receivable is a deduction a partner withheld; each
// needs its certificate on file and the credit claimed in the same Australian
// income year (FITO cannot be carried forward). Missing certificates older than
// past the S45 filing date (+14 days), and unclaimed credits close to 30 June, become issues.
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";
import { certificateDue } from "./whtdates";

type Db = ReturnType<typeof sbAdmin>;
const YOCHI_IP = 15;
const WHT_ACCOUNT = "835";
const GRACE_DAYS = 14;

const MONTHS: Record<string, number> = { january: 1, february: 2, march: 3, april: 4, may: 5, june: 6, july: 7, august: 8, september: 9, october: 10, november: 11, december: 12 };
const num = (v: unknown) => (v == null || v === "" ? 0 : Number(v));

export const incomeYear = (d: string) => {
  const y = Number(d.slice(0, 4)), m = Number(d.slice(5, 7));
  return `FY${String((m >= 7 ? y + 1 : y) % 100).padStart(2, "0")}`;
};

async function issue(db: Db, key: string, marketId: string | null, title: string, description: string, severity: string, on: boolean) {
  const { data: existing } = await db.from("issues").select("id,status").eq("source_ref", key).maybeSingle();
  if (on) {
    if (existing) await db.from("issues").update({ title, description, severity, ...(existing.status === "resolved" ? { status: "open", resolved_at: null, resolution: null } : {}) }).eq("id", existing.id);
    else await db.from("issues").insert({ source_ref: key, market_id: marketId, stream: "tax", title, description, severity, raised_by: "WHT check" });
  } else if (existing && existing.status !== "resolved") {
    await db.from("issues").update({ status: "resolved", resolved_at: new Date().toISOString().slice(0, 10), resolution: "Cleared by the WHT check." }).eq("id", existing.id);
  }
}

export async function runWht(db: Db) {
  const rows = await lakeQuery<{ inv: string; contact: string; d: string; descr: string | null; aud: number; ccy: string | null; rate: number | null }>(`
    select "Invoice Number" inv, any_value("Contact") contact, cast(max(cast("Date" as date)) as varchar) d, any_value("Description") descr,
           sum(try_cast("Net Amount" as double)) aud, any_value("TransactionCurrency") ccy, any_value(try_cast("TransactionCurrencyRate" as double)) rate
    from XeroAccountTransactionsMasterView
    where XeroOrganisationId = ${YOCHI_IP} and "Account Code" = '${WHT_ACCOUNT}' and "Invoice Number" is not null
    group by 1 having abs(sum(try_cast("Net Amount" as double))) >= 0.01`);
  const { data: markets } = await db.from("markets").select("id,code,name,xero_contacts");
  const marketFor = (c: string) => markets?.find((m) => ((m.xero_contacts ?? []) as string[]).includes(c));
  const now = new Date().toISOString();
  for (const r of rows) {
    const descr = (r.descr ?? "").replace(/^(?:[^-\n]+ - )+/, "");
    const pm = descr.match(/(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})/i);
    const outlet = descr.match(/Royalties\s+(.+?)(?:\s+\(|\s+Net\s|\n|$)/i)?.[1]?.trim() ?? null;
    await db.from("wht_items").upsert({
      org: YOCHI_IP, credit_note: r.inv, market_id: marketFor(r.contact)?.id ?? null, contact: r.contact, txn_date: r.d,
      period: pm ? `${pm[2]}-${String(MONTHS[pm[1].toLowerCase()]).padStart(2, "0")}-01` : null, outlet,
      description: descr.slice(0, 500), amount_aud: Math.round(num(r.aud) * 100) / 100,
      amount_ccy: r.rate ? Math.round(num(r.aud) * num(r.rate) * 100) / 100 : null, currency: r.ccy, income_year: incomeYear(r.d), refreshed_at: now,
    }, { onConflict: "org,credit_note" });
  }

  // issues, per market
  const { data: items } = await db.from("wht_items").select("*");

  // a certificate on file is the copy of that month's S45 filing in the compliance register
  for (const i of (items ?? []).filter((x) => x.certificate_status === "received" && x.certificate_url && x.market_id)) {
    const y = Number(String(i.txn_date).slice(0, 4)), mo = Number(String(i.txn_date).slice(5, 7));
    const s45 = new Date(Date.UTC(y, mo + 1, 15)).toISOString().slice(0, 10);
    const { data: ev } = await db.from("events").select("id,document_id,status,obligations!inner(title)").eq("market_id", i.market_id)
      .eq("starts_on", s45).ilike("obligations.title", "%S45%").maybeSingle();
    if (!ev || ev.document_id) continue;
    const { data: doc } = await db.from("documents").insert({ market_id: i.market_id, title: `S45 withholding certificate — ${i.credit_note}${i.outlet ? ` (${i.outlet})` : ""}`,
      doc_type: "declaration", version_status: "final", kind: "link", url: i.certificate_url, doc_date: i.txn_date, counterparty: "IRAS",
      notes: i.certificate_ref ? `Reference ${i.certificate_ref}` : null }).select("id").single();
    if (doc) await db.from("events").update({ document_id: doc.id, status: "filed", filed_on: ev.status === "filed" ? undefined : i.txn_date,
      reference: i.certificate_ref ?? null, filed_by: i.updated_by ?? "WHT register" }).eq("id", ev.id);
  }
  const today = new Date();
  const todayS = today.toISOString().slice(0, 10);
  const fy = incomeYear(todayS);
  const daysToYearEnd = Math.round((Date.UTC(Number(`20${fy.slice(2)}`), 5, 30) - today.getTime()) / 86400_000);
  const stats = { items: items?.length ?? 0, missing: 0, unclaimed_aud: 0 };
  for (const m of markets ?? []) {
    const mine = (items ?? []).filter((i) => i.market_id === m.id);
    if (!mine.length) continue;
    const late = mine.filter((i) => i.certificate_status !== "received" && certificateDue(i.txn_date) < todayS);
    stats.missing += mine.filter((i) => i.certificate_status !== "received").length;
    const sum = (l: typeof mine) => l.reduce((a, i) => a + Number(i.amount_aud), 0);
    await issue(db, `wht:${m.code}:certificates`, m.id,
      `${m.name}: ${late.length} withholding tax certificate${late.length === 1 ? "" : "s"} not on file`,
      `Withholding tax of AUD ${Math.round(sum(late)).toLocaleString()} is past its filing date (15th of the second month after the deduction, plus ${GRACE_DAYS} days) with no certificate recorded: ${late.map((i) => `${i.credit_note} (${i.outlet ?? ""} ${i.period?.slice(0, 7) ?? ""}, ${i.currency ?? ""} ${Math.round(Number(i.amount_ccy ?? 0)).toLocaleString()})`).join(", ")}. Ask the partner for the certificate (Singapore: copy of the IRAS S45 filing and payment), then record it on the Fees page. Without it the foreign income tax offset can be challenged.`,
      "medium", late.length > 0);
    const unclaimed = mine.filter((i) => i.income_year === fy && !i.claimed);
    stats.unclaimed_aud += sum(unclaimed);
    await issue(db, `wht:${m.code}:${fy}:claim`, m.id,
      `${m.name}: AUD ${Math.round(sum(unclaimed)).toLocaleString()} of ${fy} withholding tax credits not yet claimed`,
      `${unclaimed.length} ${fy} credits are not marked as claimed. Australian foreign income tax offsets cannot be carried forward - make sure they are in the ${fy} return, then tick them on the Fees page.`,
      daysToYearEnd < 30 ? "high" : "medium", unclaimed.length > 0 && daysToYearEnd <= 60);
  }
  return { ...stats, unclaimed_aud: Math.round(stats.unclaimed_aud) };
}

// Admin update on one item (certificate, claim, note).
export async function updateWht(db: Db, creditNote: string, change: Record<string, unknown>, who: string) {
  const patch: Record<string, unknown> = { updated_by: who };
  if (change.certificate_status !== undefined) {
    if (!["missing", "requested", "received"].includes(String(change.certificate_status))) throw new Error("Bad status");
    patch.certificate_status = change.certificate_status;
  }
  for (const k of ["certificate_url", "certificate_ref", "note"] as const) if (change[k] !== undefined) patch[k] = change[k] ? String(change[k]).slice(0, 1000) : null;
  if (change.claimed !== undefined) patch.claimed = !!change.claimed;
  if (change.suggestion === "accept" || change.suggestion === "dismiss") {
    const { data: cur } = await db.from("wht_items").select("suggestion").eq("org", YOCHI_IP).eq("credit_note", creditNote).single();
    const sg = cur?.suggestion as { url?: string | null; reference?: string | null; title?: string | null } | null;
    if (change.suggestion === "accept" && sg) {
      patch.certificate_status = "received";
      if (sg.url) patch.certificate_url = sg.url;
      if (sg.reference || sg.title) patch.certificate_ref = (sg.reference || sg.title)!.slice(0, 200);
    }
    patch.suggestion = null;
  }
  if (typeof patch.certificate_url === "string" && !/^https:\/\//.test(patch.certificate_url)) throw new Error("Certificate link must start with https://");
  const { error } = await db.from("wht_items").update(patch).eq("org", YOCHI_IP).eq("credit_note", creditNote);
  if (error) throw new Error(error.message);
  await runWht(db);
}
