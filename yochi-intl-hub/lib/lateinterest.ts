// Late-payment interest on partner invoices (server only).
//  findLateTerms:   the research agent reads the market's executed agreement for the
//                   late-payment interest clause and when royalties fall due -> proposed terms
//  computeInterest: daily, for every unpaid fee/royalty invoice: the contractual due date,
//                   days late and interest accrued (only on terms a person has confirmed)
//  draftNotice:     a chase task with an email draft (never sent) setting out the interest
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;
export type LateTerms = { market_id: string; status: string; rate_pct: number | null; rate_basis: string | null; compounding: "simple" | "monthly" | "daily" | null;
  royalty_due_day: number | null; fee_due_rule: string | null; clause_ref: string | null; quote: string | null; document_title: string | null; document_url: string | null; notes: string | null };

const S = (d: string) => z.string().describe(`${d}; "" if not stated`);
const Extract = z.object({
  found: z.boolean().describe("true if the executed agreement has a late-payment interest clause"),
  rate_pct: z.number().describe("interest rate per year as a number (10 for 10%); 0 if none or if it floats"),
  rate_basis: S("the rate in words when it floats or has a reference rate, e.g. 'RBA cash rate + 4%'"),
  compounding: z.enum(["simple", "monthly", "daily", "unknown"]),
  royalty_due_day: z.number().int().describe("day of the month after the sales month when royalties must be paid; 0 if not stated"),
  fee_due_rule: S("when other fees fall due"),
  clause_ref: S("clause numbers"),
  quote: S("exact wording of the interest clause and the royalty payment clause"),
  document_title: S("the agreement read"),
  document_url: S("its link"),
  executed: z.boolean().describe("true if the document read is the signed/executed version"),
  notes: S("anything that changes how interest applies, e.g. grace period, demand needed first, cap"),
});
const nz = (v: string) => (v.trim() ? v.trim() : null);

export async function findLateTerms(db: Db, marketId: string) {
  await db.from("late_payment_terms").upsert({ market_id: marketId, status: "searching", error: null, searched_at: new Date().toISOString() });
  try {
    const { data: m } = await db.from("markets").select("id,code,name,partner_name,entities,structure,sharepoint_folder").eq("id", marketId).single();
    const { data: fv } = await db.from("fee_verifications").select("document_title,document_url,executed").eq("market_id", marketId).eq("status", "done").order("created_at", { ascending: false }).limit(1);
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const notes = await agentLoop(`Find the late-payment terms in the EXECUTED agreement that sets the fees ${m?.partner_name ?? "the partner"} pays Yo-Chi / Yochi IP for ${m?.name} (${m?.code}).
SharePoint folder: 1.International Confidential/${m?.sharepoint_folder ?? ""} (signed agreements live in "1 Signed agreements"). ${fv?.[0]?.document_title ? `The fee check last read: ${fv[0].document_title} ${fv[0].document_url ?? ""} (${fv[0].executed ? "executed" : "may be a draft"}).` : ""}
Use search_sharepoint then read_document. Report, with clause numbers and exact wording:
1. Interest on late payment: the rate (fixed, or a reference rate plus a margin), how it is calculated (simple, compounded monthly or daily), from when it runs, any grace period, cap, or need to give notice first.
2. When royalties must be paid (e.g. "within 15 days after the end of each month") and when reports are due.
3. When other fees (initial, development, territory, design) fall due.
Say whether the document you read is executed or a draft. If there is no interest clause, say so plainly.`,
      "ask", { run: null, action: null, visibleMarkets: [marketId], isAdmin: true, marketCode: m?.code ?? null, sources }, steps, db, { model: modelFor("research"), job: "research" });
    const res = await claude("lateinterest").beta.messages.parse({
      model: modelFor("lateinterest"), max_tokens: 4000, ...fallbackFor(modelFor("lateinterest")),
      output_config: { effort: "low", format: betaZodOutputFormat(Extract) },
      messages: [{ role: "user", content: `Turn these notes into the structured late-payment terms. Use only what the notes state.\n\nNOTES:\n${notes}\n\nSOURCES: ${JSON.stringify(sources.filter((s) => s.url).slice(0, 15))}` }],
    });
    const x = res.parsed_output;
    if (!x) throw new Error("Could not read the research notes");
    await db.from("late_payment_terms").upsert({
      market_id: marketId, status: x.found || x.royalty_due_day ? "proposed" : "none_found",
      rate_pct: x.rate_pct > 0 ? x.rate_pct : null, rate_basis: nz(x.rate_basis), compounding: x.compounding === "unknown" ? null : x.compounding,
      royalty_due_day: x.royalty_due_day >= 1 && x.royalty_due_day <= 31 ? x.royalty_due_day : null, fee_due_rule: nz(x.fee_due_rule),
      clause_ref: nz(x.clause_ref), quote: nz(x.quote)?.slice(0, 4000) ?? null, document_title: nz(x.document_title), document_url: nz(x.document_url),
      notes: [x.executed ? null : "Read from a draft - check the executed copy.", nz(x.notes)].filter(Boolean).join(" ") || null,
      error: null, searched_at: new Date().toISOString(), confirmed_by: null, confirmed_at: null,
    });
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);
    await db.from("late_payment_terms").upsert({ market_id: marketId, status: "failed", error: msg.slice(0, 500) });
  }
}

const DAY = 86400_000;
// the royalty for a sales month falls due on day N of the following month (clamped to the month end)
export function royaltyDue(period: string, day: number) {
  const [y, mo] = period.split("-").map(Number);
  const last = new Date(Date.UTC(y, mo + 1, 0)).getUTCDate();
  return new Date(Date.UTC(y, mo, Math.min(day, last))).toISOString().slice(0, 10);
}
export function interestFor(amount: number, ratePct: number, compounding: string | null, days: number) {
  if (days <= 0 || !ratePct || amount <= 0) return 0;
  const r = ratePct / 100;
  const v = compounding === "monthly" ? amount * (Math.pow(1 + r / 12, days / (365 / 12)) - 1)
    : compounding === "daily" ? amount * (Math.pow(1 + r / 365, days) - 1)
    : amount * r * (days / 365);
  return Math.round(v * 100) / 100;
}

export async function computeInterest(db: Db) {
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const { data: terms } = await db.from("late_payment_terms").select("*");
  const { data: invs } = await db.from("fee_invoices").select("invoice_number,market_id,kind,period,due_date,outstanding,currency").in("kind", ["royalty", "one_off", "header_only", "advance"]);
  let n = 0;
  for (const i of invs ?? []) {
    const t = (terms ?? []).find((x) => x.market_id === i.market_id) as LateTerms | undefined;
    const confirmed = t?.status === "confirmed";
    const contractDue = i.kind === "royalty" && i.period && confirmed && t?.royalty_due_day ? royaltyDue(String(i.period).slice(0, 7), t.royalty_due_day) : null;
    const due = [contractDue, i.due_date].filter(Boolean).sort()[0] as string | undefined;   // the earlier of the agreement's and Xero's
    const out = Number(i.outstanding ?? 0);
    const days = due && out > 0 ? Math.max(0, Math.floor((Date.parse(today) - Date.parse(due)) / DAY)) : 0;
    const interest = confirmed && t?.rate_pct && days > 0 ? interestFor(out, Number(t.rate_pct), t.compounding, days) : null;
    const note = !out ? null : days <= 0 ? null
      : !t || t.status !== "confirmed" ? `${days} days late. Interest not calculated: the agreement's late-payment terms are not confirmed in the Hub yet.`
      : !t.rate_pct ? `${days} days late. ${t.rate_basis ? `Interest at ${t.rate_basis} - enter the current rate to calculate it.` : "The agreement sets no interest rate."}`
      : `${days} days late from ${due}${contractDue && contractDue !== i.due_date ? ` (the agreement's date; Xero shows ${i.due_date})` : ""}. ${i.currency} ${out.toLocaleString("en-AU", { minimumFractionDigits: 2 })} at ${t.rate_pct}% a year, ${t.compounding ?? "simple"}${t.clause_ref ? ` (${t.clause_ref})` : ""}.`;
    await db.from("fee_invoices").update({ contract_due_date: contractDue, days_late: out > 0 ? days : null, interest_accrued: interest, interest_note: note }).eq("invoice_number", i.invoice_number);
    n++;
  }
  return n;
}

// A chase task for one unpaid invoice, with an email draft (never sent) to the partner.
export async function draftNotice(db: Db, invoiceNumber: string, me: { id: string; full_name: string | null; email: string }) {
  const { data: i } = await db.from("fee_invoices").select("*").eq("invoice_number", invoiceNumber).single();
  if (!i) throw new Error("Invoice not found");
  if (!(Number(i.outstanding) > 0)) throw new Error("Nothing is outstanding on this invoice");
  const { data: m } = await db.from("markets").select("id,name,partner_name").eq("id", i.market_id).single();
  const { data: t } = await db.from("late_payment_terms").select("*").eq("market_id", i.market_id).maybeSingle();
  // the partner's finance people for this market (the reviewer checks the recipients before sending)
  const { data: links } = await db.from("contact_markets").select("contacts(full_name,email,role_title,contact_type,approved)").eq("market_id", i.market_id);
  const people = (links ?? []).map((l) => l.contacts as unknown as { full_name: string; email: string | null; role_title: string | null; contact_type: string; approved: boolean })
    .filter((p) => p?.email && p.approved && p.contact_type === "partner");
  const finance = people.filter((p) => /financ|account|cfo|controller|bookkeep|payable/i.test(p.role_title ?? ""));
  const to = (finance.length ? finance : people).map((p) => p.email as string).slice(0, 3);
  const amt = (v: number) => `${i.currency} ${Number(v).toLocaleString("en-AU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  const dueIso = i.contract_due_date ?? i.due_date;
  const due = dueIso ? new Date(`${dueIso}T00:00:00Z`).toLocaleDateString("en-AU", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "the due date";
  const withInterest = t?.status === "confirmed" && Number(i.interest_accrued) > 0;
  const subject = `${i.invoice_number} overdue${withInterest ? " - interest under the agreement" : ""} (${m?.name})`;
  const body = `Hi${m?.partner_name ? ` ${m.partner_name} team` : ""},

Our records show ${i.invoice_number}${i.description ? ` (${i.description})` : ""} for ${amt(Number(i.outstanding))} was due on ${due} and remains unpaid, now ${i.days_late ?? "several"} days overdue.
${withInterest ? `
Under ${t!.clause_ref ?? "the agreement"}, interest accrues on late payments at ${t!.rate_pct}% a year${t!.compounding && t!.compounding !== "simple" ? `, compounded ${t!.compounding}` : ""}. As at today that interest is ${amt(Number(i.interest_accrued))}, bringing the amount due to ${amt(Number(i.outstanding) + Number(i.interest_accrued))}. Interest continues to accrue until payment is received.
` : ""}
Could you please arrange payment${withInterest ? " of the invoice and the interest" : ""} this week, or let us know if there is a query on the invoice?

Kind regards,
${me.full_name ?? ""}`;
  let actionId = i.chase_action_id as string | null;
  if (!actionId) {
    const { data: a } = await db.from("actions").insert({ title: `Chase ${i.invoice_number} (${amt(Number(i.outstanding))} overdue)${withInterest ? " + interest" : ""}`,
      description: i.interest_note ?? null, market_id: i.market_id, stream: "commercial", due_date: new Date(Date.now() + 7 * DAY).toISOString().slice(0, 10),
      assignee_id: me.id, source: "system", created_by: me.id, sync_dirty: true }).select("id").single();
    actionId = a?.id ?? null;
    if (actionId) await db.from("fee_invoices").update({ chase_action_id: actionId }).eq("invoice_number", i.invoice_number);
  }
  await db.from("email_drafts").insert({ action_id: actionId, kind: "notice", to_addresses: to.join("; ") || null, subject, body });
  return { action_id: actionId, to };
}
