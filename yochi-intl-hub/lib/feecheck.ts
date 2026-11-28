// Monthly fee & recharge check (server only, no AI - plain arithmetic).
// For each market linked to a Yochi IP Xero contact, for each recent month:
//   partner sales (their own Xero org / Toast)  x  agreement royalty rate  = expected
//   royalty invoices raised by Yochi IP (Xero org 15, account 49051)       = invoiced
//   then: missing invoice, sales basis variance, wrong rate, calculation error,
//   unpaid past due date. Problems become issues (updated, never duplicated);
//   issues clear themselves when the month checks out.
// One-off fees (account 49050: franchise / territory / development) are listed
// with their payment status; overdue ones are raised too.
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";

type Db = ReturnType<typeof sbAdmin>;
const YOCHI_IP = 15;
const MONTHS: Record<string, number> = { january: 1, february: 2, march: 3, april: 4, may: 5, june: 6, july: 7, august: 8, september: 9, october: 10, november: 11, december: 12 };
const q = (s: string) => s.replace(/'/g, "''");
const ym = (d: Date) => `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
const num = (v: unknown) => (v == null || v === "" ? 0 : Number(v));

type Line = { inv: string; d: string; account_code: string; descr: string; contact: string; orig: number };
type Inv = { invoicenumber: string; status: number; currencycode: string; sub: number; due: number; paid: number; credited: number; dued: string | null; d: string; contact_name: string };

function parseRoyalty(descr: string, invDate: string) {
  const m = descr.match(/(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\s+Royalt/i);
  const period = m ? `${m[2]}-${String(MONTHS[m[1].toLowerCase()]).padStart(2, "0")}` : invDate.slice(0, 7);
  const basis = descr.match(/Net\s+(?:Sales|Revenue)\s+(?:[A-Z]{2,3}\s?\$?|[A-Z]{0,2}\$)?\s*([\d,]+(?:\.\d+)?)/i);
  const rate = descr.match(/@\s*([\d.]+)\s*%/);
  const fx = descr.match(/@\s*([\d.]+)\s*[A-Z]{3}\/[A-Z]{3}/);
  const outlet = descr.match(/Royalties\s+(.+?)\s+(?:\(|Net\s)/i)?.[1]?.trim() ?? "";
  return {
    period, outlet,
    basis: basis ? Number(basis[1].replace(/,/g, "")) : null,
    rate: rate ? Number(rate[1]) : null,
    fx: fx ? Number(fx[1]) : null,
  };
}

async function partnerSales(source: string | null, from: string): Promise<Map<string, number>> {
  const out = new Map<string, number>();
  if (!source) return out;
  if (source.startsWith("xero:")) {
    const org = Number(source.slice(5));
    const rows = await lakeQuery<{ ym: string; rev: number }>(`
      select strftime(cast("Date" as date), '%Y-%m') ym, -sum(try_cast("Net Amount" as double)) rev
      from XeroAccountTransactionsMasterView
      where XeroOrganisationId = ${org} and "Account Type" in ('REVENUE','Revenue','SALES')
        and cast("Date" as date) >= date '${from}' group by 1`);
    for (const r of rows) out.set(r.ym, num(r.rev));
  } else if (source === "toast") {
    const rows = await lakeQuery<{ ym: string; rev: number }>(`
      select substr(cast(business_date as varchar),1,4) || '-' || substr(cast(business_date as varchar),5,2) ym,
             sum(try_cast(amount as double)) rev
      from toast_checks where coalesce(cast(voided as varchar),'false') not in ('true','True','1')
        and cast(business_date as varchar) >= '${from.replace(/-/g, "")}' group by 1`);
    for (const r of rows) out.set(r.ym, num(r.rev));
  }
  return out;
}

async function raise(db: Db, key: string, marketId: string, title: string, description: string, severity: string) {
  const { data: existing } = await db.from("issues").select("id,status").eq("source_ref", key).maybeSingle();
  if (existing) {
    await db.from("issues").update({ title, description, severity, ...(existing.status === "resolved" ? { status: "open", resolved_at: null, resolution: null } : {}) }).eq("id", existing.id);
  } else {
    await db.from("issues").insert({ source_ref: key, market_id: marketId, stream: "commercial", title, description, severity, raised_by: "Fee check" });
  }
}

async function clear(db: Db, keyPrefix: string, keepKeys: Set<string>) {
  const { data: open } = await db.from("issues").select("id,source_ref").like("source_ref", `${keyPrefix}%`).neq("status", "resolved");
  for (const i of open ?? []) {
    if (!keepKeys.has(i.source_ref!)) {
      await db.from("issues").update({ status: "resolved", resolved_at: new Date().toISOString().slice(0, 10), resolution: "Cleared by the monthly fee check." }).eq("id", i.id);
    }
  }
}

export async function runFeeCheck(db: Db, monthsBack = 6) {
  const stats = { markets: 0, months: 0, ok: 0, problems: 0, one_off: 0 };
  const today = new Date();
  const start = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth() - monthsBack, 1));
  const from = start.toISOString().slice(0, 10);

  const { data: markets } = await db.from("markets").select("id,code,name,currency,xero_contacts,sales_source").neq("xero_contacts", "{}");
  const { data: terms } = await db.from("fee_terms").select("market_id,fee_type,rate_pct,currency").eq("fee_type", "royalty");

  for (const m of markets ?? []) {
    stats.markets++;
    const contacts = (m.xero_contacts as string[]).map((c) => `'${q(c)}'`).join(",");
    const lines = await lakeQuery<Line>(`
      select "Invoice Number" inv, cast(cast("Date" as date) as varchar) d, "Account Code" account_code, "Description" descr, "Contact" contact,
             -sum(try_cast("Net Amount" as double) * coalesce(try_cast("TransactionCurrencyRate" as double), 1)) orig
      from XeroAccountTransactionsMasterView
      where XeroOrganisationId = ${YOCHI_IP} and "Contact" in (${contacts}) and "Account Code" in ('49050','49051')
        and cast("Date" as date) >= date '${from}' and "Invoice Number" is not null
      group by 1,2,3,4,5`);
    const invs = await lakeQuery<Inv>(`
      select distinct invoicenumber, status, currencycode, try_cast(subtotal as double) sub, try_cast(amountdue as double) due,
             try_cast(amountpaid as double) paid, try_cast(amountcredited as double) credited,
             cast(cast(duedate as date) as varchar) dued, cast(cast(date as date) as varchar) d, contact_name
      from Invoices where XeroOrganisationId = ${YOCHI_IP} and contact_name in (${contacts}) and cast(date as date) >= date '${from}'`);
    const superseded = (i: Inv) => num(i.credited) >= 0.99 * num(i.sub) && num(i.paid) === 0 && num(i.sub) > 0;
    const inv = new Map(invs.filter((i) => ![2, 5].includes(Number(i.status)) && !superseded(i)).map((i) => [i.invoicenumber, i]));
    const keep = new Set<string>();
    const keyBase = `fee:${m.code}:`;

    // ---- one-off fees (49050) ----
    const oneOffNums = new Set(lines.filter((l) => l.account_code === "49050").map((l) => l.inv));
    for (const n of oneOffNums) {
      const h = inv.get(n);
      if (!h) continue;
      const l = lines.find((x) => x.inv === n)!;
      await db.from("fee_invoices").upsert({
        invoice_number: `${n}`, market_id: m.id, contact: h.contact_name, invoice_date: h.d, due_date: h.dued, status: ["DRAFT", "SUBMITTED", "DELETED", "AUTHORISED", "PAID", "VOIDED"][Number(h.status)] ?? String(h.status),
        currency: h.currencycode, subtotal: num(h.sub), paid: num(h.paid), credited: num(h.credited), outstanding: num(h.due),
        account: "Franchise income", description: (l.descr ?? "").replace(/^[^-]+ - /, "").slice(0, 500), checked_at: new Date().toISOString(),
      });
      stats.one_off++;
      if (num(h.due) > 0 && h.dued && h.dued < today.toISOString().slice(0, 10) && Number(h.status) === 3) {
        const key = `${keyBase}oneoff:${n}`;
        keep.add(key);
        await raise(db, key, m.id, `${m.name}: ${n} unpaid past due (${h.currencycode} ${num(h.due).toLocaleString()})`,
          `One-off fee invoice ${n} (${(l.descr ?? "").replace(/^[^-]+ - /, "").slice(0, 160)}) was due ${h.dued} and ${h.currencycode} ${num(h.due).toLocaleString()} is still outstanding.`, "high");
      }
    }

    // ---- royalties (49051), by month ----
    const term = terms?.find((t) => t.market_id === m.id);
    const sales = await partnerSales(m.sales_source, from);
    type RLine = { inv: Inv; p: ReturnType<typeof parseRoyalty>; amt: number; share: number };
    const byPeriod = new Map<string, RLine[]>();
    for (const l of lines.filter((x) => x.account_code === "49051")) {
      const h = inv.get(l.inv);
      if (!h || !num(l.orig)) continue;
      const p = parseRoyalty(l.descr ?? "", h.d);
      const share = num(h.sub) ? Math.min(1, num(l.orig) / num(h.sub)) : 1;
      byPeriod.set(p.period, [...(byPeriod.get(p.period) ?? []), { inv: h, p, amt: num(l.orig), share }]);
    }
    const months = new Set<string>([...byPeriod.keys(), ...[...sales.entries()].filter(([, v]) => v > 1000).map(([k]) => k)]);
    for (const period of [...months].sort()) {
      if (period < from.slice(0, 7) || period > ym(today)) continue;
      stats.months++;
      const list = byPeriod.get(period) ?? [];
      const [y, mo] = period.split("-").map(Number);
      const monthEnd = new Date(Date.UTC(y, mo, 0));
      const closed = (today.getTime() - monthEnd.getTime()) / 86400_000 > 14;
      const partner = sales.get(period) ?? null;
      const rate = term?.rate_pct != null ? Number(term.rate_pct) : null;
      const invoiced = list.reduce((s, x) => s + x.amt, 0);
      const basis = list.some((x) => x.p.basis != null) ? list.reduce((s, x) => s + (x.p.basis ?? 0), 0) : null;
      const invRates = [...new Set(list.map((x) => x.p.rate).filter((r): r is number => r != null))];
      const paid = list.reduce((s, x) => s + num(x.inv.paid) * x.share, 0);
      const withheld = list.reduce((s, x) => s + num(x.inv.credited) * x.share, 0);
      const outstanding = list.reduce((s, x) => s + num(x.inv.due) * x.share, 0);
      const overdue = list.filter((x) => num(x.inv.due) > 0 && x.inv.dued && x.inv.dued < today.toISOString().slice(0, 10) && Number(x.inv.status) === 3);
      const drafts = list.filter((x) => Number(x.inv.status) === 0);
      const notes: string[] = [];
      let status = "ok";
      const bump = (s: string) => {
        const rank = ["ok", "info", "pending", "check", "variance", "overdue", "missing"];
        if (rank.indexOf(s) > rank.indexOf(status)) status = s;
      };

      if (!list.length) {
        if (partner && partner > 1000) {
          const small = rate != null && (partner * rate) / 100 < 1000;
          if (closed) { bump(small ? "check" : "missing"); notes.push(`No royalty invoice for ${period} although the partner's books show sales of ${Math.round(partner).toLocaleString()}${small ? " (small - e.g. pre-opening days; confirm it was agreed not to charge)" : ""}.`); }
          else { bump("pending"); notes.push("Month not yet closed; invoice expected after month end."); }
        }
      } else {
        // invoice maths: basis x stated rate (/ fx where the invoice converts) = subtotal
        for (const x of list) {
          if (x.p.basis != null && x.p.rate != null) {
            const calc = (x.p.basis * x.p.rate) / 100 / (x.p.fx ?? 1);
            if (Math.abs(calc - x.amt) > Math.max(2, 0.005 * calc)) {
              bump("variance");
              notes.push(`${x.inv.invoicenumber}: ${x.p.basis.toLocaleString()} @ ${x.p.rate}% = ${calc.toFixed(2)} but invoiced ${x.amt.toFixed(2)}.`);
            }
          }
        }
        if (rate != null && invRates.some((r) => Math.abs(r - rate) > 0.001)) {
          bump("variance");
          notes.push(`Invoice rate ${invRates.join("/")}% differs from the agreement rate ${rate}%.`);
        }
        if (partner != null && basis != null && !list.some((x) => x.p.fx)) {
          const diff = (basis - partner) / (partner || 1);
          if (Math.abs(diff) > 0.05) { bump("variance"); notes.push(`Sales on invoices ${Math.round(basis).toLocaleString()} vs partner books ${Math.round(partner).toLocaleString()} (${(diff * 100).toFixed(1)}%).`); }
          else if (Math.abs(diff) > 0.02) { bump("check"); notes.push(`Sales on invoices ${Math.round(basis).toLocaleString()} vs partner books ${Math.round(partner).toLocaleString()} (${(diff * 100).toFixed(1)}%) - small gap, worth a look.`); }
        }
        if (partner == null) notes.push("No partner sales feed for this market - invoice maths checked only.");
        if (overdue.length) { bump("overdue"); notes.push(`Unpaid past due: ${[...new Map(overdue.map((x) => [x.inv.invoicenumber, x])).values()].map((x) => `${x.inv.invoicenumber} (${num(x.inv.due).toLocaleString()} due ${x.inv.dued})`).join(", ")}.`); }
        if (drafts.length) { bump("check"); notes.push(`Still in draft: ${drafts.map((x) => x.inv.invoicenumber).join(", ")}.`); }
        if (withheld > 0) notes.push(`${withheld.toLocaleString()} withheld/credited (e.g. withholding tax) - check the WHT certificate is on file.`);
      }

      const expected = partner != null && rate != null ? Math.round(partner * rate) / 100 : null;
      await db.from("fee_checks").upsert({
        market_id: m.id, period: `${period}-01`, fee_type: "royalty", currency: list[0]?.inv.currencycode ?? term?.currency ?? m.currency,
        partner_sales: partner, invoiced_basis: basis, rate_pct: rate, invoice_rate_pct: invRates[0] ?? null, expected, invoiced: list.length ? invoiced : null,
        paid: list.length ? paid : null, withheld: list.length ? withheld : null, outstanding: list.length ? outstanding : null,
        invoice_numbers: [...new Set(list.map((x) => x.inv.invoicenumber))].join(", ") || null, status, notes: notes.join(" ") || null,
        checked_at: new Date().toISOString(),
      }, { onConflict: "market_id,period,fee_type" });

      if (["missing", "variance", "overdue"].includes(status)) {
        const key = `${keyBase}royalty:${period}`;
        keep.add(key);
        const label = { missing: "royalty not invoiced", variance: "royalty doesn't reconcile", overdue: "royalty unpaid past due" }[status as "missing"];
        await raise(db, key, m.id, `${m.name} ${period}: ${label}`, notes.join(" "), status === "variance" ? "medium" : "high");
        stats.problems++;
      } else stats.ok++;
    }
    await clear(db, keyBase, keep);
  }
  return stats;
}
