// Recharges check (server only, no AI). For each re-bill account in
// intl.recharge_accounts: costs (+) and recoveries (-) from the lake; recoveries
// clear the oldest costs first, so what stays open is the newest spend. Costs
// open for more than 60 days and recharge invoices unpaid past due become
// issues, which clear themselves once recharged / paid.
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";

type Db = ReturnType<typeof sbAdmin>;
const AGE_LIMIT = 60;
const MIN_ISSUE = 5000;
const num = (v: unknown) => (v == null || v === "" ? 0 : Number(v));
const r2 = (v: number) => Math.round(v * 100) / 100;
const STATUS_NAMES = ["DRAFT", "SUBMITTED", "DELETED", "AUTHORISED", "PAID", "VOIDED"];

type L = { d: string; src: string; contact: string | null; descr: string | null; inv: string | null; amt: number };

async function issue(db: Db, key: string, marketId: string | null, title: string, description: string, severity: string, on: boolean) {
  const { data: existing } = await db.from("issues").select("id,status").eq("source_ref", key).maybeSingle();
  if (on) {
    if (existing) await db.from("issues").update({ title, description, severity, ...(existing.status === "resolved" ? { status: "open", resolved_at: null, resolution: null } : {}) }).eq("id", existing.id);
    else await db.from("issues").insert({ source_ref: key, market_id: marketId, stream: "commercial", title, description, severity, raised_by: "Recharges check" });
  } else if (existing && existing.status !== "resolved") {
    await db.from("issues").update({ status: "resolved", resolved_at: new Date().toISOString().slice(0, 10), resolution: "Cleared by the recharges check." }).eq("id", existing.id);
  }
}

export async function runRecharges(db: Db) {
  const today = new Date();
  const todayS = today.toISOString().slice(0, 10);
  const { data: accounts } = await db.from("recharge_accounts").select("*").eq("enabled", true);
  const { data: markets } = await db.from("markets").select("id,name");
  const stats = { accounts: 0, lines: 0, unrecovered: 0, aged: 0, overdue: 0 };
  for (const a of accounts ?? []) {
    const lines = await lakeQuery<L>(`
      select cast(cast("Date" as date) as varchar) d, "Source" src, "Contact" contact, "Description" descr, "Invoice Number" inv,
             sum(try_cast("Net Amount" as double)) amt
      from XeroAccountTransactionsMasterView
      where XeroOrganisationId = ${Number(a.org)} and "Account Code" = '${String(a.account_code).replace(/'/g, "''")}'
      group by 1,2,3,4,5 having abs(sum(try_cast("Net Amount" as double))) >= 0.01 order by 1`);
    stats.accounts++;
    // FIFO: recoveries clear the oldest costs
    let pool = lines.filter((l) => num(l.amt) < 0).reduce((s, l) => s - num(l.amt), 0);
    const rows = lines.map((l) => {
      const amt = num(l.amt);
      let open = 0;
      if (amt > 0) { const used = Math.min(pool, amt); pool -= used; open = amt - used; }
      const age = Math.round((today.getTime() - new Date(`${l.d}T00:00:00Z`).getTime()) / 86400_000);
      return { org: a.org, account_code: a.account_code, market_id: a.market_id, txn_date: l.d, source: l.src, contact: l.contact,
        description: (l.descr ?? "").replace(/^[^-]+ - /, "").slice(0, 500), invoice_number: l.inv, amount: r2(amt), open_amount: r2(open), age_days: age };
    });
    await db.from("recharge_lines").delete().eq("org", a.org).eq("account_code", a.account_code);
    for (let i = 0; i < rows.length; i += 500) await db.from("recharge_lines").insert(rows.slice(i, i + 500));
    stats.lines += rows.length;

    const costs = rows.filter((x) => x.amount > 0).reduce((s, x) => s + x.amount, 0);
    const recovered = -rows.filter((x) => x.amount < 0).reduce((s, x) => s + x.amount, 0);
    const openRows = rows.filter((x) => x.open_amount > 0.005);
    const aged = openRows.filter((x) => x.age_days > AGE_LIMIT).reduce((s, x) => s + x.open_amount, 0);
    const unrecovered = costs - recovered;

    // recharge invoices raised from this account and their payment status
    const invNums = [...new Set(rows.filter((x) => x.source === "Receivable Invoice" && x.invoice_number).map((x) => x.invoice_number!))];
    let overdueN = 0, overdueAmt = 0;
    const overdueList: string[] = [];
    if (invNums.length) {
      const invs = await lakeQuery<{ invoicenumber: string; status: number; currencycode: string; total: number; due: number; dued: string | null; d: string; contact_name: string; reference: string | null }>(`
        select distinct invoicenumber, status, currencycode, try_cast(total as double) total, try_cast(amountdue as double) due,
               cast(cast(duedate as date) as varchar) dued, cast(cast(date as date) as varchar) d, contact_name, reference
        from Invoices where XeroOrganisationId = ${Number(a.org)} and invoicenumber in (${invNums.map((n) => `'${n.replace(/'/g, "''")}'`).join(",")})`);
      // the lake can hold the same invoice more than once (snapshots with a different amount still owed): keep one per
      // invoice - the lowest amount due is the latest - or the save rejects the whole batch and overdue counts it twice
      const one = new Map<string, (typeof invs)[number]>();
      for (const i of invs) { const k = i.invoicenumber, cur = one.get(k); if (!cur || num(i.due) < num(cur.due)) one.set(k, i); }
      const recs = [...one.values()].filter((i) => ![2, 5].includes(Number(i.status))).map((i) => ({
        org: a.org, invoice_number: i.invoicenumber, market_id: a.market_id, account_code: a.account_code, contact: i.contact_name,
        invoice_date: i.d, due_date: i.dued, currency: i.currencycode, total: num(i.total), outstanding: num(i.due),
        status: STATUS_NAMES[Number(i.status)] ?? String(i.status),
        description: rows.find((x) => x.invoice_number === i.invoicenumber && x.description)?.description?.slice(0, 300) ?? i.reference,
      }));
      for (let i = 0; i < recs.length; i += 500) {
        const { error } = await db.from("recharge_invoices").upsert(recs.slice(i, i + 500), { onConflict: "org,invoice_number" });
        if (error) console.error(`[recharges] saving invoices for ${a.label}: ${error.message}`);   // recorded in db_errors; carry on with the other accounts
      }
      for (const i of recs) if (i.outstanding > 0 && i.due_date && i.due_date < todayS && i.status === "AUTHORISED") {
        overdueN++; overdueAmt += i.outstanding; overdueList.push(`${i.invoice_number} (${i.currency} ${Math.round(i.outstanding).toLocaleString()}, due ${i.due_date})`);
      }
    }

    await db.from("recharge_summary").upsert({
      org: a.org, account_code: a.account_code, market_id: a.market_id, label: a.label, costs: r2(costs), recovered: r2(recovered),
      unrecovered: r2(unrecovered), aged_60: r2(aged), oldest_open: openRows[0]?.txn_date ?? null,
      last_recovery: [...rows].reverse().find((x) => x.amount < 0)?.txn_date ?? null,
      overdue_invoices: overdueN, overdue_amount: r2(overdueAmt), checked_at: today.toISOString(),
    }, { onConflict: "org,account_code" });
    stats.unrecovered += unrecovered;
    stats.aged += aged;
    stats.overdue += overdueN;

    const who = a.market_id ? markets?.find((m) => m.id === a.market_id)?.name ?? a.label : "Yochi IP";
    const top = openRows.filter((x) => x.age_days > AGE_LIMIT).sort((x, y) => y.open_amount - x.open_amount).slice(0, 5)
      .map((x) => `${x.txn_date} ${x.contact ?? x.source}: ${Math.round(x.open_amount).toLocaleString()}`).join("; ");
    await issue(db, `recharge:${a.org}:${a.account_code}:aged`, a.market_id,
      `${who}: AUD ${Math.round(aged).toLocaleString()} of costs not recharged after ${AGE_LIMIT} days`,
      `${a.org_name}, ${a.label} (${a.account_code}): AUD ${Math.round(unrecovered).toLocaleString()} paid on ${who}'s behalf and not yet recharged, of which AUD ${Math.round(aged).toLocaleString()} is more than ${AGE_LIMIT} days old (oldest open ${openRows[0]?.txn_date}). Largest: ${top}. Raise the recharge invoice, or move the cost if it is not rechargeable.`,
      aged > 50000 ? "high" : "medium", aged >= MIN_ISSUE);
    await issue(db, `recharge:${a.org}:${a.account_code}:overdue`, a.market_id,
      `${who}: ${overdueN} recharge invoice${overdueN === 1 ? "" : "s"} unpaid past due`,
      `${a.org_name} recharge invoices unpaid past their due date: ${overdueList.slice(0, 10).join(", ")}${overdueList.length > 10 ? ` and ${overdueList.length - 10} more` : ""}.`,
      "medium", overdueN > 0);
  }
  return { ...stats, unrecovered: Math.round(stats.unrecovered), aged: Math.round(stats.aged) };
}
