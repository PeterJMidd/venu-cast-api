// Monthly market review (server only). Facts are gathered from the Hub for the
// month (checklist moves from the audit log, actions, issues, royalty checks,
// minimums, P&L pack, email updates, new playbooks), then Claude writes a
// short board-level review with a RAG status. market_id null = group review.
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;

const monthBounds = (period: string) => {
  const start = new Date(`${period.slice(0, 7)}-01T00:00:00Z`);
  const end = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 1));
  return { start: start.toISOString(), end: end.toISOString(), first: start.toISOString().slice(0, 10), next: end.toISOString().slice(0, 10) };
};

async function marketFacts(db: Db, marketIds: string[], period: string) {
  const { start, end, first, next } = monthBounds(period);
  const nextEnd = new Date(Date.UTC(new Date(next).getUTCFullYear(), new Date(next).getUTCMonth() + 1, 1)).toISOString().slice(0, 10);
  const [checklist, moves, actionsDone, actionsOpen, issuesAll, fees, mins, packs, emails, knowledge, oneOff, sched, recharges] = await Promise.all([
    selectAll((a, b) => db.from("checklist_items").select("market_id,stream,status").in("market_id", marketIds).order("id").range(a, b)).then((data) => ({ data })),
    selectAll((a, b) => db.from("audit_log").select("row_id,new_row,old_row,at").eq("table_name", "checklist_items").eq("op", "UPDATE").gte("at", start).lt("at", end).order("at").order("id").range(a, b)).then((data) => ({ data })),
    db.from("actions").select("title,market_id,completed_at,assignee_text,assignee_id").in("market_id", marketIds).eq("status", "done").gte("completed_at", start).lt("completed_at", end),
    db.from("actions").select("title,market_id,due_date,priority,requested_by,assignee_id").in("market_id", marketIds).not("status", "in", "(done,cancelled)").order("due_date"),
    db.from("issues").select("title,market_id,severity,status,raised_at,resolved_at,resolution").in("market_id", marketIds),
    db.from("fee_checks").select("market_id,period,status,currency,partner_sales,expected,invoiced,outstanding,notes").in("market_id", marketIds).eq("period", first),
    db.from("minimum_checks").select("market_id,status,notes").in("market_id", marketIds),
    db.from("pnl_packs").select("market_id,currency,data,commentary").in("market_id", marketIds).eq("period", first),
    db.from("comments").select("body,author_text,created_at,actions!inner(title,market_id)").like("author_text", "Email from%").in("actions.market_id", marketIds).gte("created_at", start).lt("created_at", end).limit(40),
    db.from("knowledge").select("title,market_id,created_at").in("market_id", marketIds).gte("created_at", start).lt("created_at", end),
    db.from("fee_invoices").select("invoice_number,market_id,subtotal,outstanding,due_date,currency,description").in("market_id", marketIds).gt("outstanding", 0),
    db.from("fee_schedule").select("label,amount,billed,currency,due_rule,pattern,status,state,note").in("market_id", marketIds).eq("is_current", true).neq("pattern", "total"),
    db.from("recharge_summary").select("label,costs,recovered,unrecovered,aged_60,oldest_open,last_recovery,overdue_invoices,overdue_amount").in("market_id", marketIds),
  ]);
  const ids = new Set(marketIds);
  const items = checklist.data ?? [];
  const progress = { done: items.filter((c) => c.status === "done").length, total: items.filter((c) => c.status !== "na").length,
    blocked: items.filter((c) => c.status === "blocked").length };
  const completedThisMonth = (moves.data ?? []).filter((m) => {
    const n = m.new_row as { status?: string; market_id?: string; title?: string } | null;
    const o = m.old_row as { status?: string } | null;
    return n && ids.has(n.market_id ?? "") && n.status === "done" && o?.status !== "done";
  }).map((m) => (m.new_row as { title: string }).title);
  const today = new Date().toISOString().slice(0, 10);
  const open = actionsOpen.data ?? [];
  const pnl = (packs.data ?? []).map((p) => {
    const d = p.data as { lines: { key: string; label: string; values: number[] }[]; partial: string | null };
    const get = (k: string) => d.lines.find((l) => l.key === k)?.values ?? [];
    return { market_id: p.market_id, currency: p.currency, sales: get("sales"), ebitda: get("ebitda"), net_profit: get("net_profit"),
      note: d.partial, columns: "2 months ago, last month, this month, same month last year",
      headline: (p.commentary ?? "").split("\n").slice(0, 6).join(" ").slice(0, 900) };
  });
  return {
    checklist_progress: progress,
    checklist_completed_this_month: completedThisMonth,
    actions_completed_this_month: (actionsDone.data ?? []).map((a) => a.title),
    overdue: open.filter((a) => a.due_date && a.due_date < today).map((a) => `${a.title} (due ${a.due_date})`),
    due_next_month: open.filter((a) => a.due_date && a.due_date >= next && a.due_date < nextEnd).map((a) => `${a.title} (${a.due_date})`),
    asked_by_janine: open.filter((a) => /janine|\bJ\b/i.test(a.requested_by ?? "")).map((a) => a.title),
    issues_open: (issuesAll.data ?? []).filter((i) => i.status !== "resolved").map((i) => `${i.severity}: ${i.title}`),
    issues_raised_this_month: (issuesAll.data ?? []).filter((i) => i.raised_at >= first && i.raised_at < next).map((i) => i.title),
    issues_resolved_this_month: (issuesAll.data ?? []).filter((i) => i.resolved_at && i.resolved_at >= first && i.resolved_at < next).map((i) => `${i.title} - ${i.resolution ?? ""}`),
    royalty_checks: fees.data ?? [],
    royalty_minimums: mins.data ?? [],
    unpaid_one_off_fees: oneOff.data ?? [],
    agreement_fee_register: (sched.data ?? []).map((f) => ({ ...f, status: f.state ?? f.status })),
    recharges_aud: recharges.data ?? [],
    pnl,
    email_updates: (emails.data ?? []).map((e) => `${e.author_text}: ${e.body.slice(0, 300)}`),
    new_playbooks: (knowledge.data ?? []).map((k) => k.title),
  };
}

async function write(system: string, prompt: string) {
  const client = claude("review");
  const res = await client.beta.messages.create({
    model: modelFor("review"),
    max_tokens: 8000,
    ...fallbackFor(modelFor("review")),
    output_config: { effort: "medium" },
    system,
    messages: [{ role: "user", content: prompt }],
  });
  if (res.stop_reason === "refusal") throw new Error("Review declined");
  return res.content.filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === "text").map((b) => b.text).join("\n");
}

const SYSTEM = "You write Yo-Chi's monthly international market reviews for the chair and CFO. Plain English, numbers and names, short bullets, no filler, nothing that isn't in the facts. Australian English.";

function parseRag(body: string): "green" | "amber" | "red" | null {
  const m = body.match(/RAG:\s*(green|amber|red)/i);
  return m ? (m[1].toLowerCase() as "green" | "amber" | "red") : null;
}

export async function buildMarketReview(db: Db, marketId: string, period: string, userId: string | null) {
  const { data: m } = await db.from("markets").select("id,code,name,stage,rag,partner_name,structure,yochi_share,summary,next_milestone,next_milestone_date").eq("id", marketId).single();
  if (!m) throw new Error("Market not found");
  const { data: kids } = await db.from("markets").select("id").eq("parent_id", marketId);
  const ids = [marketId, ...(kids ?? []).map((k) => k.id)];
  const facts = await marketFacts(db, ids, period);
  const body = await write(SYSTEM, `Market: ${JSON.stringify(m)}
Month under review: ${period.slice(0, 7)}
Facts for the month: ${JSON.stringify(facts).slice(0, 120000)}

Write markdown. First line exactly "RAG: green|amber|red" (your overall judgement for the month), then:
## Summary (3 sentences: where the market stands and the month's net movement)
## Progress this month (what was completed - checklist and actions)
## Financials (P&L headline if a pack exists; royalties invoiced/paid; minimums; anything unpaid; agreement fees not yet billed (agreement_fee_register: not_found/part); costs paid for the market not yet recharged (recharges_aud, AUD) - say "no P&L pack" if none)
## Risks and issues
## Decisions needed
## Priorities for next month (numbered, with owners/dates where known)`);
  const rag = parseRag(body);
  const clean = body.replace(/^RAG:.*\n?/im, "").trim();
  await db.from("market_reviews").delete().eq("market_id", marketId).eq("period", `${period.slice(0, 7)}-01`);
  await db.from("market_reviews").insert({ market_id: marketId, period: `${period.slice(0, 7)}-01`, rag, body: clean, data: facts, generated_by: userId });
  return { market: m.code, rag };
}

export async function buildGroupReview(db: Db, period: string, userId: string | null) {
  const p = `${period.slice(0, 7)}-01`;
  const { data: markets } = await db.from("markets").select("id,code,name,stage,rag,next_milestone").eq("is_active", true).eq("confirmed", true).order("sort");
  const { data: reviews } = await db.from("market_reviews").select("market_id,rag,body").eq("period", p).not("market_id", "is", null);
  const ids = (markets ?? []).map((m) => m.id);
  const facts = await marketFacts(db, ids, period);
  const perMarket = (markets ?? []).map((m) => {
    const r = reviews?.find((x) => x.market_id === m.id);
    return { code: m.code, name: m.name, stage: m.stage, hub_rag: m.rag, review_rag: r?.rag ?? null, review_summary: r?.body.split("\n").slice(0, 8).join(" ").slice(0, 700) ?? null };
  });
  const body = await write(SYSTEM, `Group international review for ${period.slice(0, 7)}.
Markets and their monthly reviews: ${JSON.stringify(perMarket)}
Group-wide facts for the month: ${JSON.stringify(facts).slice(0, 100000)}

Write markdown. First line exactly "RAG: green|amber|red" for the international business overall, then:
## The month in brief (4-6 bullets)
## Market scorecard (a markdown table: Market | Stage | RAG | One-line status)
## Money (royalties and fees invoiced, collected, overdue; agreement fees not billed; costs not recharged; P&L headlines where packs exist)
## Top risks and issues
## Decisions needed from the board / chair
## Next month's priorities`);
  const rag = parseRag(body);
  const clean = body.replace(/^RAG:.*\n?/im, "").trim();
  await db.from("market_reviews").delete().is("market_id", null).eq("period", p);
  await db.from("market_reviews").insert({ market_id: null, period: p, rag, body: clean, data: { per_market: perMarket }, generated_by: userId });
  return { market: "GROUP", rag };
}

// markets worth a monthly review: signed, setting up or trading (not the pipeline)
export async function reviewableMarkets(db: Db) {
  const { data } = await db.from("markets").select("id,code").eq("is_active", true).eq("confirmed", true).in("stage", ["signed", "setting_up", "trading"]).is("parent_id", null);
  const { data: kids } = await db.from("markets").select("id,code").eq("is_active", true).eq("confirmed", true).in("stage", ["setting_up", "trading"]).not("parent_id", "is", null);
  return [...(data ?? []), ...(kids ?? [])];
}
