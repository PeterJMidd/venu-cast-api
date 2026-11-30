// Weekly international briefing (server only): a one-page board-level update
// built every Monday from what changed in the Hub that week. Stored in the
// Hub (intl.briefings); never emailed.
import Anthropic from "@anthropic-ai/sdk";
import { claude, modelFor } from "./ai";
import { summariseDecisions } from "./decisioncount";
import type { sbAdmin } from "./supabase/server";

type Db = ReturnType<typeof sbAdmin>;

export function mondayOf(d = new Date()) {
  const x = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()));
  x.setUTCDate(x.getUTCDate() - ((x.getUTCDay() + 6) % 7));
  return x.toISOString().slice(0, 10);
}

export async function generateBriefing(db: Db, weekStart = mondayOf()) {
  const since = new Date(new Date(weekStart).getTime() - 7 * 86400_000).toISOString();
  const today = new Date().toISOString().slice(0, 10);
  const in14 = new Date(Date.now() + 14 * 86400_000).toISOString().slice(0, 10);
  const [{ data: markets }, { data: done }, { data: open }, { data: issues }, { data: emails }, { data: events }, { data: fees }, { data: people }, { data: unpaidFees }, { data: unbilled }, { data: recharges }] = await Promise.all([
    db.from("markets").select("id,code,name,stage,rag,partner_name,summary,next_milestone,next_milestone_date").eq("is_active", true).eq("confirmed", true).order("sort"),
    db.from("actions").select("title,market_id,completed_at,assignee_id").eq("status", "done").gte("completed_at", since),
    db.from("actions").select("title,market_id,due_date,assignee_id,priority,requested_by").not("status", "in", "(done,cancelled)").lte("due_date", in14).order("due_date"),
    db.from("issues").select("title,market_id,severity,status,created_at,resolved_at").or(`status.neq.resolved,resolved_at.gte.${since.slice(0, 10)}`),
    db.from("comments").select("body,author_text,created_at,actions(title,market_id)").like("author_text", "Email from%").gte("created_at", since).limit(40),
    db.from("events").select("title,starts_on,market_id").gte("starts_on", today).lte("starts_on", in14).order("starts_on"),
    db.from("fee_checks").select("market_id,period,status,notes,outstanding,currency").in("status", ["missing", "variance", "overdue"]),
    db.from("profiles").select("id,full_name").eq("is_active", true),
    db.from("fee_invoices").select("invoice_number,market_id,kind,currency,outstanding,due_date,contract_due_date,days_late,interest_accrued,interest_note,description").gt("outstanding", 0),
    db.from("fee_schedule").select("market_id,label,amount,billed,currency,due_rule,status,state").eq("is_current", true).eq("pattern", "one_off").in("status", ["not_found", "part"]),
    db.from("recharge_summary").select("market_id,label,unrecovered,aged_60,overdue_invoices,overdue_amount").gt("unrecovered", 1000),
  ]);
  const decisions = await summariseDecisions(db);
  const mk = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const who = (id: string | null) => people?.find((p) => p.id === id)?.full_name ?? "unassigned";
  const snapshot = {
    week_of: weekStart,
    markets,
    completed_last_week: (done ?? []).map((a) => `[${mk(a.market_id)}] ${a.title} (${who(a.assignee_id)})`),
    overdue: (open ?? []).filter((a) => a.due_date! < today).map((a) => `[${mk(a.market_id)}] ${a.title} - due ${a.due_date} - ${who(a.assignee_id)}`),
    due_next_14_days: (open ?? []).filter((a) => a.due_date! >= today).map((a) => `[${mk(a.market_id)}] ${a.title} - ${a.due_date} - ${who(a.assignee_id)}${a.requested_by ? ` (asked by ${a.requested_by})` : ""}`),
    issues: (issues ?? []).map((i) => ({ ...i, market_id: mk(i.market_id) })),
    email_updates: (emails ?? []).map((c) => ({ from: c.author_text, on: (c.actions as unknown as { title: string })?.title, text: c.body.slice(0, 400) })),
    dates_next_14_days: (events ?? []).map((e) => `${e.starts_on} [${mk(e.market_id)}] ${e.title}`),
    fee_problems: (fees ?? []).map((f) => ({ ...f, market_id: mk(f.market_id) })),
    compliance: {
      deadlines_verified_against_official_rules: `${decisions.obligations.verified} of ${decisions.obligations.total}`,
      urgent_problems_found_by_the_checks: decisions.urgent.map((u) => ({ ...u, market_id: mk(u.market_id) })),
      hub_dates_found_wrong_not_yet_corrected: decisions.wrong_dates.map((w) => ({ ...w, market_id: mk(w.market_id) })),
      decisions_waiting: decisions.groups,
    },
    money_to_collect: {
      unpaid_fee_and_royalty_invoices: (unpaidFees ?? []).map((f) => ({ ...f, market_id: mk(f.market_id), overdue: (f.days_late ?? 0) > 0 || (!!f.due_date && f.due_date < today) })),
      agreement_fees_not_billed: (unbilled ?? []).filter((f) => !f.state).map((f) => ({ ...f, market_id: mk(f.market_id) })),
      costs_not_recharged_aud: (recharges ?? []).map((r) => ({ ...r, market_id: r.market_id ? mk(r.market_id) : "Yochi IP" })),
    },
  };

  const client = claude("briefing");
  const res = await client.beta.messages.create({
    model: modelFor("briefing"),
    max_tokens: 8000,
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default",
    output_config: { effort: "medium" },
    system: "You write the weekly international update for Yo-Chi's chair and CFO. One page, plain English, numbers and names, no filler, no speculation beyond the data. Australian English.",
    messages: [{
      role: "user",
      content: `Write the update for the week of ${weekStart} from this Hub snapshot:\n${JSON.stringify(snapshot).slice(0, 150000)}\n\nMarkdown, exactly these sections:
## The week in brief (3-5 bullets: the most important moves)
## Market by market (one line per market with anything happening: stage, what moved, what's next; skip markets with nothing new)
## Money to collect (2-4 bullets from money_to_collect: overdue fee and royalty invoices with days late and any interest accrued under the agreement, agreement fees not billed, costs not recharged; amounts with currency; skip if empty)
## Compliance (from the compliance checks: how many deadlines are verified; the critical and high urgent problems, each with market, what and act-by date; any Hub dates found wrong; how many decisions are waiting. Skip what is empty)
## Needs a decision or attention (numbered; overdue items, high issues, fee problems, anything asked by Janine)
## Coming up (next 14 days)
Do not invent anything not in the snapshot.`,
    }],
  });
  if (res.stop_reason === "refusal") throw new Error("Briefing declined");
  const body = res.content.filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === "text").map((b) => b.text).join("\n");
  await db.from("briefings").upsert({ week_start: weekStart, body, generated_at: new Date().toISOString() }, { onConflict: "week_start" });
  return { week_start: weekStart, chars: body.length };
}
