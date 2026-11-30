// Monthly P&L meeting pack for one market (server only).
// Partner P&L comes from the partner's own Xero in the lake (account-level,
// classified by account type + name); Toast-only markets get sales only.
// Columns: the month, the 2 months before, and the same month last year.
// Optional AI commentary: headline, drivers, questions for the partner, agenda.
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";

type Db = ReturnType<typeof sbAdmin>;

export const LINES = [
  { key: "sales", label: "Sales" },
  { key: "other_income", label: "Other income" },
  { key: "cogs", label: "Cost of goods" },
  { key: "gross_profit", label: "Gross profit", total: true },
  { key: "labour", label: "Labour" },
  { key: "occupancy", label: "Occupancy" },
  { key: "royalty", label: "Royalty to Yo-Chi" },
  { key: "other_opex", label: "Other operating costs" },
  { key: "ebitda", label: "EBITDA", total: true },
  { key: "depreciation", label: "Depreciation & amortisation" },
  { key: "interest", label: "Interest" },
  { key: "tax", label: "Income tax" },
  { key: "net_profit", label: "Net profit", total: true },
] as const;

function classify(type: string, name: string): string | null {
  const t = type.toLowerCase();
  const n = name.toLowerCase();
  if (t === "revenue") return "sales";
  if (t === "otherincome" || t === "other income") return "other_income";
  if (t === "direct costs") return "cogs";
  if (!["expense", "overheads", "depreciation"].includes(t)) return null; // balance sheet
  if (/depreciat|amortis|amortiz/.test(n) || t === "depreciation") return "depreciation";
  if (/^taxation$|income tax|corporate tax/.test(n)) return "tax";
  if (/interest/.test(n)) return "interest";
  if (/royalt/.test(n)) return "royalty";
  if (/wage|salar|cpf|national insurance|casual|levy|superann|payroll|staff (cost|benefit)/.test(n)) return "labour";
  if (/^rent|rent -|rates$|^rates|outgoing|service charge/.test(n)) return "occupancy";
  return "other_opex";
}

const monthKey = (d: Date) => `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`;

export async function buildPack(db: Db, marketId: string, period: string, userId: string | null, withCommentary: boolean) {
  const { data: m } = await db.from("markets").select("id,code,name,currency,sales_source,yochi_share,summary").eq("id", marketId).single();
  if (!m) throw new Error("Market not found");
  if (!m.sales_source) throw new Error(`No P&L source for ${m.name} yet`);
  const p = new Date(`${period.slice(0, 7)}-01T00:00:00Z`);
  const months = [-2, -1, 0].map((k) => monthKey(new Date(Date.UTC(p.getUTCFullYear(), p.getUTCMonth() + k, 1))));
  const ly = monthKey(new Date(Date.UTC(p.getUTCFullYear() - 1, p.getUTCMonth(), 1)));
  const cols = [...months, ly];
  const values: Record<string, number[]> = Object.fromEntries(LINES.map((l) => [l.key, cols.map(() => 0)]));
  const accounts: { account: string; line: string; values: number[] }[] = [];
  let currency = m.currency;

  if (m.sales_source.startsWith("xero:")) {
    const org = Number(m.sales_source.slice(5));
    const rows = await lakeQuery<{ ym: string; atype: string; acct: string; amt: number; ccy: string }>(`
      select strftime(cast("Date" as date), '%Y-%m') ym, "Account Type" atype, "Account" acct,
             -sum(try_cast("Net Amount" as double)) amt, any_value("BaseCurrency") ccy
      from XeroAccountTransactionsMasterView
      where XeroOrganisationId = ${org} and strftime(cast("Date" as date), '%Y-%m') in (${cols.map((c) => `'${c}'`).join(",")})
      group by 1,2,3`);
    for (const r of rows) {
      const line = classify(r.atype ?? "", r.acct ?? "");
      if (!line) continue;
      currency = r.ccy || currency;
      const i = cols.indexOf(r.ym);
      // income lines positive, cost lines positive numbers too (shown as costs)
      const v = ["sales", "other_income"].includes(line) ? Number(r.amt) : -Number(r.amt);
      values[line][i] += v;
      let a = accounts.find((x) => x.account === r.acct);
      if (!a) { a = { account: r.acct, line, values: cols.map(() => 0) }; accounts.push(a); }
      a.values[i] += v;
    }
  } else if (m.sales_source === "toast") {
    const rows = await lakeQuery<{ ym: string; amt: number }>(`
      select substr(cast(business_date as varchar),1,4) || '-' || substr(cast(business_date as varchar),5,2) ym, sum(try_cast(amount as double)) amt
      from toast_checks where coalesce(cast(voided as varchar),'false') not in ('true','True','1')
        and substr(cast(business_date as varchar),1,6) in (${cols.map((c) => `'${c.replace("-", "")}'`).join(",")}) group by 1`);
    for (const r of rows) values.sales[cols.indexOf(r.ym)] += Number(r.amt);
    const { data: fee } = await db.from("fee_terms").select("rate_pct").eq("market_id", m.id).eq("fee_type", "royalty").maybeSingle();
    if (fee?.rate_pct) values.royalty = values.sales.map((s) => (s * Number(fee.rate_pct)) / 100);
    currency = "USD";
  }

  for (let i = 0; i < cols.length; i++) {
    values.gross_profit[i] = values.sales[i] + values.other_income[i] - values.cogs[i];
    values.ebitda[i] = values.gross_profit[i] - values.labour[i] - values.occupancy[i] - values.royalty[i] - values.other_opex[i];
    values.net_profit[i] = values.ebitda[i] - values.depreciation[i] - values.interest[i] - values.tax[i];
  }
  const data = {
    months: cols, labels: [...months.map((c) => c), `${ly} (LY)`],
    lines: LINES.map((l) => ({ key: l.key, label: l.label, total: "total" in l ? l.total : false, values: values[l.key].map((v) => Math.round(v)) })),
    accounts: accounts.filter((a) => a.values.some((v) => Math.abs(v) >= 500)).sort((a, b) => b.values[2] - a.values[2]),
    partial: m.sales_source === "toast" ? "Toast sales only - no partner P&L in the data lake yet; royalty is estimated from the agreement rate." : null,
    yochi_share: m.yochi_share,
  };

  let commentary: string | null = null;
  if (withCommentary) {
    const [{ data: actions }, { data: issues }, { data: fees }] = await Promise.all([
      db.from("actions").select("title,status,due_date").eq("market_id", m.id).not("status", "in", "(done,cancelled)").order("due_date").limit(30),
      db.from("issues").select("title,severity,status").eq("market_id", m.id).neq("status", "resolved"),
      db.from("fee_checks").select("period,status,notes,outstanding").eq("market_id", m.id).order("period", { ascending: false }).limit(4),
    ]);
    const client = claude("pnl");
    const res = await client.beta.messages.create({
      model: modelFor("pnl"),
      max_tokens: 6000,
      ...fallbackFor(modelFor("pnl")),
      output_config: { effort: "medium" },
      system: "You prepare the monthly P&L meeting pack for a Yo-Chi international partner market (frozen yoghurt JV / franchise). Write for the Yo-Chi CFO and chair: crisp, numeric, no filler. Australian English. Percentages are of sales.",
      messages: [{
        role: "user",
        content: `Market: ${m.name} (${currency}). Yo-Chi economic share: ${m.yochi_share ?? "n/a"}%.
Month under review: ${months[2]}. Columns: ${data.labels.join(", ")}.
P&L lines: ${JSON.stringify(data.lines)}
Largest accounts: ${JSON.stringify(data.accounts.slice(0, 25))}
${data.partial ?? ""}
Open actions: ${JSON.stringify(actions ?? [])}
Open issues: ${JSON.stringify(issues ?? [])}
Royalty checks: ${JSON.stringify(fees ?? [])}

Write markdown with exactly these sections:
## Headline (2-3 sentences: sales, EBITDA and margin vs last month and last year)
## What moved (bullets: the 3-5 biggest drivers with numbers and % of sales; flag anything unusual such as one-off costs, negative accounts, missing months)
## Questions for the partner (numbered, specific)
## Proposed agenda (numbered, include royalty/fees status and open actions that need a decision)
If last-year figures are zero, say the comparison isn't available rather than calling it growth.`,
      }],
    });
    if (res.stop_reason !== "refusal")
      commentary = res.content.filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === "text").map((b) => b.text).join("\n");
  }

  const row = { market_id: m.id, period: `${months[2]}-01`, currency, source: m.sales_source, data, generated_by: userId, generated_at: new Date().toISOString(),
    ...(withCommentary ? { commentary } : {}) };
  const { error } = await db.from("pnl_packs").upsert(row, { onConflict: "market_id,period" });
  if (error) throw new Error(error.message);
  return { market: m.code, period: months[2], ebitda: data.lines.find((l) => l.key === "ebitda")!.values[2], commentary: !!commentary };
}
