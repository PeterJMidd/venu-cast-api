// Monthly fee & recharge check (server only, no AI - plain arithmetic).
// For each market linked to a Yochi IP Xero contact, for each recent month:
//   partner sales (their own Xero org / Toast)  x  agreement royalty rate  = expected
//   royalty invoices raised by Yochi IP (Xero org 15, account 49051)       = invoiced
//   then: missing invoice, sales basis variance, wrong rate, calculation error,
//   unpaid past due date. Problems become issues (updated, never duplicated);
//   issues clear themselves when the month checks out.
// Up-front fees (49050 franchise income and 21100 income received in advance,
// all time) are listed with their payment status; overdue ones are raised too.
// They feed the agreement fee register (feeschedule.ts).
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";
import { refreshSchedule } from "./feeschedule";

type Db = ReturnType<typeof sbAdmin>;
const YOCHI_IP = 15;
const MONTHS: Record<string, number> = { january: 1, february: 2, march: 3, april: 4, may: 5, june: 6, july: 7, august: 8, september: 9, october: 10, november: 11, december: 12 };
const q = (s: string) => s.replace(/'/g, "''");
const ym = (d: Date) => `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;
const num = (v: unknown) => (v == null || v === "" ? 0 : Number(v));

type Line = { inv: string; d: string; account_code: string; descr: string; contact: string; orig: number };
type Inv = { invoicenumber: string; status: number; currencycode: string; sub: number; due: number; paid: number; credited: number; dued: string | null; d: string; contact_name: string; reference?: string | null };

export function parseRoyalty(descr: string, invDate: string) {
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
  const stats = { markets: 0, months: 0, ok: 0, problems: 0, one_off: 0, store_lines: 0, minimums: 0, schedule: 0 };
  const today = new Date();
  const start = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth() - monthsBack, 1));
  const from = start.toISOString().slice(0, 10);

  const { data: markets } = await db.from("markets").select("id,code,name,currency,xero_contacts,sales_source").neq("xero_contacts", "{}");
  const { data: terms } = await db.from("fee_terms").select("market_id,fee_type,rate_pct,currency").eq("fee_type", "royalty");
  const { data: allMarkets } = await db.from("markets").select("id,parent_id,code,name");
  const { data: stores } = await db.from("stores").select("id,market_id,name,aliases");
  const norm = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
  // a market's invoices can cover stores in its child markets (SEA -> Thailand)
  const storeFor = (marketId: string, outlet: string) => {
    if (!outlet) return null;
    const scope = new Set([marketId, ...(allMarkets ?? []).filter((x) => x.parent_id === marketId).map((x) => x.id)]);
    return (stores ?? []).find((st) => scope.has(st.market_id) &&
      [st.name, ...(st.aliases ?? [])].some((n: string) => norm(n) === norm(outlet) || norm(outlet).startsWith(norm(n))))?.id ?? null;
  };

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

    // ---- up-front fees: 49050 franchise income + 21100 income in advance, all time ----
    stats.one_off += await captureUpfront(db, m, contacts, keyBase, keep);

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
      await db.from("royalty_lines").upsert({
        market_id: m.id, store_id: storeFor(m.id, p.outlet), period: `${p.period}-01`, outlet: p.outlet || "",
        basis: p.basis, rate_pct: p.rate, invoiced: Math.round(num(l.orig) * 100) / 100, currency: h.currencycode,
        invoice_number: l.inv, checked_at: new Date().toISOString(),
      }, { onConflict: "invoice_number,period,outlet" });
      stats.store_lines++;
    }
    // each royalty invoice into the invoice register, so unpaid royalties show in money to collect
    const royaltyInvs = new Map<string, { h: Inv; periods: Set<string>; outlets: Set<string> }>();
    for (const [period, list] of byPeriod) for (const x of list) {
      const r = royaltyInvs.get(x.inv.invoicenumber) ?? { h: x.inv, periods: new Set<string>(), outlets: new Set<string>() };
      r.periods.add(period); if (x.p.outlet) r.outlets.add(x.p.outlet);
      royaltyInvs.set(x.inv.invoicenumber, r);
    }
    for (const [num_, r] of royaltyInvs) {
      const periods = [...r.periods].sort();
      await db.from("fee_invoices").upsert({
        invoice_number: num_, market_id: m.id, contact: r.h.contact_name, invoice_date: r.h.d, due_date: r.h.dued ?? null,
        status: STATUS_NAMES[Number(r.h.status)] ?? String(r.h.status), kind: "royalty", period: `${periods[periods.length - 1]}-01`,
        currency: r.h.currencycode, subtotal: num(r.h.sub), paid: num(r.h.paid), credited: num(r.h.credited), outstanding: num(r.h.due),
        account: "Royalty income", description: `Royalty ${periods.join(", ")}${r.outlets.size ? ` - ${[...r.outlets].join(", ")}` : ""}`.slice(0, 500),
        checked_at: new Date().toISOString(),
      });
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
  stats.minimums = await runMinimums(db);
  stats.schedule = await refreshSchedule(db);
  return stats;
}

const STATUS_NAMES = ["DRAFT", "SUBMITTED", "DELETED", "AUTHORISED", "PAID", "VOIDED"];

// Every up-front fee invoice and credit note for a market's Xero contacts, all
// time. Line detail exists in the lake only from 1 Jul 2026; older invoices
// are kept as headers (amount only) so agreement fees can still be matched.
async function captureUpfront(db: Db, m: { id: string; name: string }, contacts: string, keyBase: string, keep: Set<string>) {
  const today = new Date().toISOString().slice(0, 10);
  const lines = await lakeQuery<Line>(`
    select "Invoice Number" inv, min(cast(cast("Date" as date) as varchar)) d, "Account Code" account_code, string_agg(distinct "Description", ' | ') descr, any_value("Contact") contact,
           -sum(try_cast("Net Amount" as double) * coalesce(try_cast("TransactionCurrencyRate" as double), 1)) orig
    from XeroAccountTransactionsMasterView
    where XeroOrganisationId = ${YOCHI_IP} and "Contact" in (${contacts}) and "Account Code" in ('49050','21100') and "Invoice Number" is not null
    group by 1,3`);
  const firstLine = (await lakeQuery<{ d: string }>(`select cast(min(cast("Date" as date)) as varchar) d from XeroAccountTransactionsMasterView where XeroOrganisationId = ${YOCHI_IP}`))[0]?.d ?? "2026-07-01";
  const invs = await lakeQuery<Inv>(`
    select distinct invoicenumber, status, currencycode, try_cast(subtotal as double) sub, try_cast(amountdue as double) due,
           try_cast(amountpaid as double) paid, try_cast(amountcredited as double) credited,
           cast(cast(duedate as date) as varchar) dued, cast(cast(date as date) as varchar) d, contact_name, reference
    from Invoices where XeroOrganisationId = ${YOCHI_IP} and contact_name in (${contacts}) and invoicetypedescribed = 'AccountsReceivable'`);
  const byNum = new Map(invs.map((i) => [i.invoicenumber, i]));
  const clean = (x: string | null) => (x ?? "").split(" | ").map((d) => d.replace(/^[^-]+ - /, "")).join(" | ").slice(0, 500);
  let n = 0;
  const seen = new Set<string>();
  for (const l of lines) {
    if (seen.has(l.inv)) continue;
    seen.add(l.inv);
    const h = byNum.get(l.inv);
    const all = lines.filter((x) => x.inv === l.inv);
    const kind = l.inv.startsWith("CN") || (!h && num(l.orig) < 0) ? "credit" : all.some((x) => x.account_code === "49050") ? "one_off" : "advance";
    if (h && [2, 5].includes(Number(h.status))) continue;
    if (h && num(h.credited) >= 0.99 * num(h.sub) && num(h.paid) === 0 && num(h.sub) > 0) continue; // superseded
    const amount = all.reduce((s, x) => s + num(x.orig), 0);
    await db.from("fee_invoices").upsert({
      invoice_number: l.inv, market_id: m.id, contact: h?.contact_name ?? l.contact, invoice_date: h?.d ?? l.d, due_date: h?.dued ?? null,
      status: h ? STATUS_NAMES[Number(h.status)] ?? String(h.status) : "CREDIT NOTE", kind,
      currency: h?.currencycode ?? null, subtotal: h ? num(h.sub) : Math.round(amount * 100) / 100, paid: h ? num(h.paid) : 0, credited: h ? num(h.credited) : 0,
      outstanding: h ? num(h.due) : 0, account: kind === "advance" ? "Income received in advance" : kind === "credit" ? "Credit note" : "Franchise income",
      description: clean(l.descr), checked_at: new Date().toISOString(),
    });
    n++;
    if (h && num(h.due) > 0 && h.dued && h.dued < today && Number(h.status) === 3) {
      const key = `${keyBase}oneoff:${l.inv}`;
      keep.add(key);
      await raise(db, key, m.id, `${m.name}: ${l.inv} unpaid past due (${h.currencycode} ${num(h.due).toLocaleString()})`,
        `Fee invoice ${l.inv} (${clean(l.descr).slice(0, 160)}) was due ${h.dued} and ${h.currencycode} ${num(h.due).toLocaleString()} is still outstanding.`, "high");
    }
  }
  // headers from before line detail: amount only, used to match agreement fees
  for (const h of invs.filter((i) => i.d < firstLine && ![2, 5].includes(Number(i.status)) && num(i.sub) > 0)) {
    if (seen.has(h.invoicenumber)) continue;
    await db.from("fee_invoices").upsert({
      invoice_number: h.invoicenumber, market_id: m.id, contact: h.contact_name, invoice_date: h.d, due_date: h.dued,
      status: STATUS_NAMES[Number(h.status)] ?? String(h.status), kind: "header_only", currency: h.currencycode, subtotal: num(h.sub),
      paid: num(h.paid), credited: num(h.credited), outstanding: num(h.due), account: "Before line detail (amount only)",
      description: h.reference || null, checked_at: new Date().toISOString(),
    });
  }
  return n;
}

// Royalty minimums per store: each trading store's agreement year runs from
// its opening date. Royalty invoiced so far is projected to a full year and
// compared with the minimum in the market's (or parent market's) fee terms.
async function runMinimums(db: Db) {
  const today = new Date();
  const { data: stores } = await db.from("stores").select("id,market_id,name,opened_on,status,minimum_applies").eq("status", "trading").eq("minimum_applies", true);
  const { data: markets } = await db.from("markets").select("id,parent_id,name,code");
  const { data: mins } = await db.from("fee_terms").select("market_id,amount,currency,basis").eq("fee_type", "minimum");
  let n = 0;
  for (const st of stores ?? []) {
    const mk = markets?.find((x) => x.id === st.market_id);
    const term = mins?.find((t) => t.market_id === st.market_id) ?? mins?.find((t) => t.market_id === mk?.parent_id);
    if (!term?.amount) continue;
    const key = `fee:${mk?.code}:minimum:${st.id}`;
    if (!st.opened_on) {
      await db.from("minimum_checks").upsert({ market_id: st.market_id, store_id: st.id, year_start: "1900-01-01", minimum: term.amount, currency: term.currency,
        status: "n/a", notes: "Opening date not recorded - add it on the market page so the agreement year can be worked out.", checked_at: today.toISOString() },
        { onConflict: "store_id,year_start" });
      continue;
    }
    // current agreement year
    const opened = new Date(`${st.opened_on}T00:00:00Z`);
    const ys = new Date(opened);
    while (new Date(Date.UTC(ys.getUTCFullYear() + 1, ys.getUTCMonth(), ys.getUTCDate())) <= today) ys.setUTCFullYear(ys.getUTCFullYear() + 1);
    const yearStart = ys.toISOString().slice(0, 10);
    const { data: lines } = await db.from("royalty_lines").select("period,invoiced,currency").eq("store_id", st.id).gte("period", `${yearStart.slice(0, 7)}-01`);
    const same = (lines ?? []).filter((l) => !term.currency || l.currency === term.currency);
    const toDate = same.reduce((s, l) => s + Number(l.invoiced), 0);
    const lastPeriod = same.map((l) => l.period).sort().pop();
    const coveredTo = lastPeriod ? new Date(Date.UTC(Number(lastPeriod.slice(0, 4)), Number(lastPeriod.slice(5, 7)), 0)) : ys;
    const days = Math.max(0, Math.round((coveredTo.getTime() - ys.getTime()) / 86400_000) + 1);
    const minimum = Number(term.amount);
    const prorata = Math.round((minimum * days) / 365);
    const projected = days ? Math.round((toDate / days) * 365) : 0;
    let status = "on_track";
    if (days < 60) status = "too_early";
    else if (projected < 0.85 * minimum) status = "shortfall";
    else if (projected < minimum) status = "at_risk";
    const notes = `${st.name}: ${term.currency} ${Math.round(toDate).toLocaleString()} royalty invoiced over ${days} days of the agreement year from ${yearStart}` +
      ` (pro-rata minimum ${term.currency} ${prorata.toLocaleString()}); projected ${term.currency} ${projected.toLocaleString()} vs minimum ${minimum.toLocaleString()}.` +
      (lines && same.length < lines.length ? " Some invoices are in another currency and were left out." : "");
    await db.from("minimum_checks").upsert({ market_id: st.market_id, store_id: st.id, year_start: yearStart, minimum, currency: term.currency,
      royalty_to_date: Math.round(toDate), days_elapsed: days, prorata_due: prorata, projected, status, notes, checked_at: today.toISOString() },
      { onConflict: "store_id,year_start" });
    if ((status === "shortfall" || status === "at_risk") && days >= 90) {
      await raise(db, key, st.market_id, `${mk?.name} - ${st.name}: royalty ${status === "shortfall" ? "below" : "close to"} the annual minimum`, notes, status === "shortfall" ? "high" : "medium");
    } else {
      await db.from("issues").update({ status: "resolved", resolved_at: today.toISOString().slice(0, 10), resolution: "Back on track against the minimum." })
        .eq("source_ref", key).neq("status", "resolved");
    }
    n++;
  }
  return n;
}
