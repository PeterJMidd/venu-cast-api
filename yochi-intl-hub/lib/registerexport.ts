// The compliance register as an Excel workbook, for advisers and auditors (server only).
// Sheets: Obligations (with how each date was verified), Deadlines (6 months back,
// 12 ahead, with filing status and the copy), Overdue invoices (with interest), Open issues.
// Pass the signed-in person's own client so the workbook holds only what they can see.
import ExcelJS from "exceljs";
import type { SupabaseClient } from "@supabase/supabase-js";

type Col = { header: string; key: string; width: number; date?: boolean; money?: boolean };

export async function buildRegisterWorkbook(db: SupabaseClient) {
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const from = new Date(Date.now() - 183 * 86400_000).toISOString().slice(0, 10);
  const to = new Date(Date.now() + 366 * 86400_000).toISOString().slice(0, 10);
  const [{ data: markets }, { data: obs }, { data: evs }, { data: invs }, { data: issues }] = await Promise.all([
    db.from("markets").select("id,name,code"),
    db.from("obligations").select("id,market_id,title,entity,authority,stream,frequency,first_due,due_rule,owed_by,owner_text,evidence,needs_verification,verified_at,verified_by,source_url,source_quote,entity_facts").eq("is_active", true),
    db.from("events").select("market_id,title,starts_on,status,filed_on,filed_by,reference,obligation_id,documents(title,url)").eq("kind", "deadline").gte("starts_on", from).lte("starts_on", to).order("starts_on"),
    db.from("fee_invoices").select("market_id,invoice_number,description,currency,outstanding,due_date,contract_due_date,days_late,interest_accrued,interest_note").gt("outstanding", 0),
    db.from("issues").select("market_id,title,severity,status,raised_by,raised_at,description").neq("status", "resolved").order("raised_at", { ascending: false }),
  ]);
  const mk = (id: string | null) => (id ? markets?.find((m) => m.id === id)?.name ?? "" : "Group");
  const nextDue = (oid: string) => evs?.find((e) => e.obligation_id === oid && e.starts_on >= today && e.status === "open")?.starts_on ?? null;
  const d = (s: string | null | undefined) => (s ? new Date(`${s.slice(0, 10)}T00:00:00Z`) : null);

  const wb = new ExcelJS.Workbook();
  wb.creator = "Yo-Chi International Hub";
  wb.created = new Date();
  const sheet = (name: string, cols: Col[], rows: Record<string, unknown>[]) => {
    const ws = wb.addWorksheet(name, { views: [{ state: "frozen", ySplit: 1 }] });
    ws.columns = cols.map((c) => ({ header: c.header, key: c.key, width: c.width, style: c.date ? { numFmt: "d mmm yyyy" } : c.money ? { numFmt: "#,##0.00" } : {} }));
    ws.getRow(1).font = { bold: true };
    ws.getRow(1).fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FFEFEFEA" } };
    for (const r of rows) ws.addRow(r);
    ws.autoFilter = { from: { row: 1, column: 1 }, to: { row: 1, column: cols.length } };
    ws.eachRow((row, i) => { if (i > 1) row.alignment = { vertical: "top", wrapText: true }; });
    return rows.length;
  };

  const counts = {
    obligations: sheet("Obligations", [
      { header: "Market", key: "market", width: 18 }, { header: "Entity", key: "entity", width: 22 }, { header: "Obligation", key: "title", width: 44 },
      { header: "Authority", key: "authority", width: 18 }, { header: "Who", key: "owed", width: 15 }, { header: "Frequency", key: "frequency", width: 11 },
      { header: "Next due", key: "next", width: 12, date: true }, { header: "Rule", key: "rule", width: 40 }, { header: "Date verified?", key: "verified", width: 24 },
      { header: "Our facts used", key: "facts", width: 40 }, { header: "Source", key: "source", width: 40 }, { header: "Rule wording", key: "quote", width: 50 },
      { header: "Owner", key: "owner", width: 18 }, { header: "Copy to keep", key: "evidence", width: 28 },
    ], [...(obs ?? [])].sort((a, b) => mk(a.market_id).localeCompare(mk(b.market_id)) || a.title.localeCompare(b.title)).map((o) => ({
      market: mk(o.market_id), entity: o.entity, title: o.title, authority: o.authority, owed: o.owed_by === "partner" ? "Partner owes us" : "We lodge",
      frequency: String(o.frequency).replace("_", "-"), next: d(nextDue(o.id)), rule: o.due_rule,
      verified: o.needs_verification ? "Not yet (date from the plan)" : `Yes, ${String(o.verified_at ?? "").slice(0, 10)}${o.verified_by ? ` by ${o.verified_by}` : ""}`,
      facts: o.entity_facts, source: o.source_url, quote: o.source_quote, owner: o.owner_text, evidence: o.evidence,
    }))),
    deadlines: sheet("Deadlines", [
      { header: "Due", key: "due", width: 12, date: true }, { header: "Market", key: "market", width: 18 }, { header: "Filing", key: "title", width: 46 },
      { header: "Status", key: "status", width: 14 }, { header: "Filed on", key: "filed", width: 12, date: true }, { header: "Filed by", key: "by", width: 16 },
      { header: "Reference", key: "ref", width: 18 }, { header: "Copy on file", key: "copy", width: 44 }, { header: "Late?", key: "late", width: 8 },
    ], (evs ?? []).map((e) => {
      const doc = e.documents as unknown as { title: string | null; url: string | null } | null;
      return { due: d(e.starts_on), market: mk(e.market_id), title: e.title, status: String(e.status).replace("_", " "), filed: d(e.filed_on), by: e.filed_by, ref: e.reference,
        copy: doc ? (doc.url && /^https?:/.test(doc.url) ? { text: doc.title ?? "Open", hyperlink: doc.url } : doc.title) : e.status === "filed" ? "MISSING" : "",
        late: e.starts_on < today && ["open", "in_progress"].includes(e.status) ? "Yes" : "" };
    })),
    overdue_invoices: sheet("Overdue invoices", [
      { header: "Market", key: "market", width: 18 }, { header: "Invoice", key: "inv", width: 12 }, { header: "What", key: "what", width: 36 },
      { header: "Currency", key: "ccy", width: 9 }, { header: "Unpaid", key: "amt", width: 14, money: true }, { header: "Due (agreement)", key: "cdue", width: 15, date: true },
      { header: "Due (Xero)", key: "xdue", width: 12, date: true }, { header: "Days late", key: "days", width: 10 }, { header: "Interest to date", key: "int", width: 15, money: true },
      { header: "Basis", key: "note", width: 60 },
    ], (invs ?? []).filter((i) => (i.days_late ?? 0) > 0).sort((a, b) => (b.days_late ?? 0) - (a.days_late ?? 0)).map((i) => ({
      market: mk(i.market_id), inv: i.invoice_number, what: i.description, ccy: i.currency, amt: Number(i.outstanding), cdue: d(i.contract_due_date), xdue: d(i.due_date),
      days: i.days_late, int: i.interest_accrued != null ? Number(i.interest_accrued) : null, note: i.interest_note,
    }))),
    issues: sheet("Open issues", [
      { header: "Market", key: "market", width: 18 }, { header: "Severity", key: "sev", width: 10 }, { header: "Issue", key: "title", width: 60 },
      { header: "Status", key: "status", width: 12 }, { header: "Raised", key: "raised", width: 12, date: true }, { header: "Raised by", key: "by", width: 28 }, { header: "Detail", key: "detail", width: 80 },
    ], (issues ?? []).map((i) => ({ market: mk(i.market_id), sev: i.severity, title: i.title, status: i.status, raised: d(i.raised_at), by: i.raised_by, detail: i.description }))),
  };
  return { buffer: await wb.xlsx.writeBuffer(), filename: `Yo-Chi compliance register ${today}.xlsx`, counts };
}
