// The 7am executive update (server only), emailed to Peter each morning.
// Requested explicitly by Peter on 29 Nov 2026 - the one scheduled email besides task
// notifications and the digest. Facts come from the Hub; Claude writes the headline,
// the short summary and the recommendations from those facts only.
import { claude, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { esc, sendMail, wrap } from "./mail";
import { summariseDecisions } from "./decisioncount";
import { snapshotMetrics, weekOnWeek } from "./metrics";
import { checkHealth } from "./health";
import { jobLabel, melbDay, summariseSpend, type UsageRow } from "./ai";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const DAY = 86400_000;
const melb = (d = new Date()) => d.toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");

export async function gatherExec(db: Db) {
  const now = Date.now();
  const since = new Date(now - DAY).toISOString();
  const today = melb();
  const in7 = melb(new Date(now + 7 * DAY));
  const [{ data: markets }, { data: people }, { data: added }, { data: done }, { data: open }, { data: lateFilings }, { data: filed }, { data: invs }, { data: runs }, { data: drafts }, { data: reviews }, { data: mails }, { data: issues }] = await Promise.all([
    db.from("markets").select("id,name,code,stage").eq("is_active", true).eq("confirmed", true),
    db.from("profiles").select("id,full_name").eq("is_active", true),
    db.from("actions").select("title,market_id,assignee_id,due_date,source,requested_by").gte("created_at", since),
    db.from("actions").select("title,market_id,assignee_id").eq("status", "done").gte("completed_at", since),
    selectAll((a, b) => db.from("actions").select("title,market_id,assignee_id,due_date,priority,status").not("status", "in", "(done,cancelled)").order("id").range(a, b)).then((data) => ({ data })),
    db.from("events").select("title,market_id,starts_on").eq("kind", "deadline").in("status", ["open", "in_progress"]).lt("starts_on", today).order("starts_on"),
    db.from("events").select("title,market_id,filed_on").eq("status", "filed").gte("filed_on", melb(new Date(now - DAY))),
    db.from("fee_invoices").select("invoice_number,market_id,currency,outstanding,days_late,interest_accrued").gt("outstanding", 0).gt("days_late", 0).order("days_late", { ascending: false }),
    db.from("agent_runs").select("mode,status").gte("created_at", since),
    db.from("email_drafts").select("id").gte("created_at", since),
    db.from("source_reviews").select("file_name,findings").gte("created_at", since),
    db.from("email_items").select("relevance").gte("created_at", since),
    db.from("issues").select("title,market_id,severity").neq("status", "resolved").in("severity", ["critical", "high"]),
  ]);
  const mk = (id: string | null) => markets?.find((m) => m.id === id)?.name ?? "Group";
  const who = (id: string | null) => people?.find((p) => p.id === id)?.full_name ?? "unassigned";
  const overdue = (open ?? []).filter((a) => a.due_date && a.due_date < today);
  const dueSoon = (open ?? []).filter((a) => a.due_date && a.due_date >= today && a.due_date <= in7);
  const dec = await summariseDecisions(db);
  await snapshotMetrics(db).catch(() => 0);   // so the comparison uses this morning's numbers
  const wow = await weekOnWeek(db).catch(() => null);
  const health = (await checkHealth(db).catch(() => [])).filter((c) => c.status !== "ok");
  const { data: hubClosed } = await db.from("completion_checks").select("evidence,actions(title)").eq("status", "auto_closed").gte("created_at", since).limit(20);
  const { count: looksDone } = await db.from("completion_checks").select("id", { count: "exact", head: true }).eq("status", "pending");
  const { data: waits } = await db.from("waits").select("party_type,party_name,waiting_for,since,chases,status,actions(title)").neq("status", "resolved").order("since").limit(200);
  const { data: outbox } = await selectAll((a, b) => db.from("email_drafts").select("kind,created_at").eq("status", "draft").order("id").range(a, b)).then((data) => ({ data }));
  const { data: risky } = await db.from("actions").select("title,market_id,assignee_id,due_date,risk,risk_note,risk_next_step,risk_since").in("risk", ["at_risk", "late"]).not("status", "in", "(done,cancelled)").order("due_date").limit(200);
  const { data: learned } = await db.from("learned_rules").select("rule,scope").eq("source", "learned").eq("status", "active").gte("created_at", since).limit(10);
  // yesterday's AI spend (Melbourne day), from the meter on every Claude call (lib/ai.ts)
  const aiRows = await selectAll<UsageRow>((a, b) => db.from("ai_usage").select("at,job,model,input,output,cache_read,cache_write,cost_usd,status,error").gte("at", new Date(Date.now() - 50 * 3600_000).toISOString()).order("id").range(a, b) as never).catch(() => [] as UsageRow[]);
  const yday = melbDay(new Date(Date.now() - 86400_000).toISOString());
  const aiY = summariseSpend(aiRows.filter((r) => melbDay(r.at) === yday));
  const { data: gate } = await db.rpc("ai_gate");
  const count = <T,>(rows: T[] | null, key: (r: T) => string) => (rows ?? []).reduce<Record<string, number>>((a, r) => { const k = key(r); a[k] = (a[k] ?? 0) + 1; return a; }, {});
  return {
    date: today,
    open_tasks: open?.length ?? 0,
    added: (added ?? []).map((a) => ({ title: a.title, market: mk(a.market_id), owner: who(a.assignee_id), due: a.due_date, from: a.requested_by ?? a.source })),
    achieved: (done ?? []).map((a) => ({ title: a.title, market: mk(a.market_id), by: who(a.assignee_id) })),
    overdue_tasks: overdue.sort((a, b) => String(a.due_date).localeCompare(String(b.due_date))).map((a) => ({ title: a.title, market: mk(a.market_id), owner: who(a.assignee_id), due: a.due_date, priority: a.priority })),
    overdue_by_owner: count(overdue, (a) => who(a.assignee_id)),
    due_next_7_days: dueSoon.length,
    overdue_filings: (lateFilings ?? []).map((e) => ({ title: e.title, market: mk(e.market_id), due: e.starts_on })),
    filed_yesterday: (filed ?? []).map((e) => ({ title: e.title, market: mk(e.market_id) })),
    money_overdue: (invs ?? []).map((i) => ({ invoice: i.invoice_number, market: mk(i.market_id), amount: `${i.currency ?? ""} ${n0(Number(i.outstanding))}`, days_late: i.days_late, interest: Number(i.interest_accrued ?? 0) })),
    critical_problems: dec.urgent.filter((u) => u.severity === "critical").map((u) => ({ market: mk(u.market_id), title: u.title, act_by: u.act_by })),
    high_issues: (issues ?? []).map((i) => ({ market: mk(i.market_id), title: i.title, severity: i.severity })),
    decisions_waiting: dec.total, decision_groups: dec.groups,
    deadlines_verified: `${dec.obligations.verified} of ${dec.obligations.total}`,
    hub_overnight: { agent_runs: count(runs, (r) => `${r.mode}:${r.status}`), email_drafts_prepared: drafts?.length ?? 0,
      documents_read: reviews?.length ?? 0, document_updates_proposed: (reviews ?? []).reduce((a, r) => a + ((r.findings ?? []) as unknown[]).length, 0),
      emails_captured: mails?.length ?? 0, relevant_emails: (mails ?? []).filter((m) => m.relevance).length },
    learned_yesterday: (learned ?? []).map((r) => r.rule),
    drafts_ready_to_send: { total: outbox?.length ?? 0, chases: (outbox ?? []).filter((d) => d.kind === "chase").length,
      older_than_3_days: (outbox ?? []).filter((d) => d.created_at < new Date(now - 3 * DAY).toISOString()).length },
    waiting_on_others: (() => { const w = (waits ?? []) as unknown as { party_type: string; party_name: string; waiting_for: string; since: string; chases: number; status: string; actions: { title: string } | null }[];
      const row = (x: (typeof w)[number]) => ({ who: x.party_name, for: x.waiting_for.slice(0, 160), task: x.actions?.title, since: x.since, chases: x.chases });
      return { external: w.filter((x) => x.party_type === "external").length, escalate: w.filter((x) => x.status === "escalate").map(row),
        longest_external: w.filter((x) => x.party_type === "external" && x.status !== "escalate").slice(0, 5).map(row), internal: w.filter((x) => x.party_type === "internal").map(row) }; })(),
    closed_by_hub_on_evidence: ((hubClosed ?? []) as unknown as { evidence: string; actions: { title: string } | null }[]).map((c) => ({ task: c.actions?.title, evidence: c.evidence.slice(0, 200) })),
    tasks_that_look_done_awaiting_a_yes: looksDone ?? 0,
    ai_spend_yesterday: { total_usd: Math.round(aiY.total * 100) / 100, calls: aiY.calls, daily_cap_usd: gate ? Number(gate.cap) : null, limit_hit: !!aiY.limitAt,
      top_jobs: aiY.jobs.slice(0, 3).map((j) => `${jobLabel(j.job)} US$${j.cost.toFixed(2)}`) },
    hub_health_problems: health.length ? health.map((c) => `${c.status === "fail" ? "PROBLEM" : "check"}: ${c.name} - ${c.detail}`) : "none - every scheduled job and queue is running",
    week_on_week: wow ?? "not available yet (history started 29 Nov 2026)",
    delivery_risk: { late: (risky ?? []).filter((r) => r.risk === "late").length, at_risk: (risky ?? []).filter((r) => r.risk === "at_risk").length,
      newly_flagged: (risky ?? []).filter((r) => r.risk_since && r.risk_since >= since).map((r) => ({ title: r.title, market: mk(r.market_id), owner: who(r.assignee_id), due: r.due_date, risk: r.risk, why: r.risk_note, next_step: r.risk_next_step })),
      by_owner: count(risky, (r) => who(r.assignee_id)) },
  };
}
export type ExecFacts = Awaited<ReturnType<typeof gatherExec>>;

const Write = z.object({
  headline: z.string().describe("one line, under 90 characters: the state of the international business today"),
  status: z.enum(["on track", "watch", "action needed"]),
  summary: z.string().describe("3-5 sentences for the CFO: what moved, what is at risk, what needs a decision"),
  recommendations: z.array(z.object({
    action: z.string().describe("specific, doable today or this week"),
    owner: z.string(), by: z.string().describe("date or 'today'"), why: z.string(),
  })).describe("the 5 most valuable things to do next, most important first"),
  watch: z.array(z.string()).describe("up to 4 other things worth knowing (risks, patterns, upcoming)"),
});

export async function writeExec(facts: ExecFacts) {
  const res = await claude("execupdate").beta.messages.parse({
    model: modelFor("execupdate"), max_tokens: 6000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "medium", format: betaZodOutputFormat(Write) },
    system: "You write Yo-Chi's 7am international executive update for the CFO (Peter). Plain Australian English, numbers and names, no filler, nothing not in the facts. Recommendations must be concrete actions with an owner and a date, chosen for impact: money owed, legal/tax exposure, deadlines, then progress.",
    messages: [{ role: "user", content: `Facts from the International Hub for ${facts.date}:\n${JSON.stringify(facts).slice(0, 120000)}` }],
  });
  if (!res.parsed_output) throw new Error("Could not write the exec update");
  return res.parsed_output;
}

const li = (items: string[]) => items.length ? `<ul style="font-size:13px;margin:4px 0;padding-left:18px">${items.map((x) => `<li style="margin-bottom:3px">${x}</li>`).join("")}</ul>` : `<p style="font-size:13px;color:#666;margin:4px 0">None.</p>`;
const h = (t: string) => `<p style="font-size:14px;font-weight:700;margin:16px 0 4px;color:#1d683d">${esc(t)}</p>`;

export function renderExec(f: ExecFacts, w: z.infer<typeof Write>, site: string) {
  const colour = { "on track": "#1d683d", watch: "#b7791f", "action needed": "#c53030" }[w.status];
  const tile = (label: string, value: string | number, red = false) =>
    `<td style="padding:8px 10px;border:1px solid #eee;text-align:center"><div style="font-size:11px;color:#666">${label}</div><div style="font-size:18px;font-weight:700;color:${red ? "#c53030" : "#111"}">${value}</div></td>`;
  return wrap(`Exec update - ${f.date}`, `
  <div style="border-left:4px solid ${colour};padding:6px 10px;background:#fafafa;margin-bottom:10px">
    <div style="font-size:12px;font-weight:700;text-transform:uppercase;color:${colour}">${esc(w.status)}</div>
    <div style="font-size:15px;font-weight:600">${esc(w.headline)}</div>
  </div>
  <p style="font-size:13px;line-height:1.5">${esc(w.summary)}</p>
  <table style="border-collapse:collapse;width:100%;margin:8px 0"><tr>
    ${tile("Open tasks", f.open_tasks)}${tile("Added (24h)", f.added.length)}${tile("Achieved (24h)", f.achieved.length)}
    ${tile("Overdue tasks", f.overdue_tasks.length, f.overdue_tasks.length > 0)}${tile("Overdue filings", f.overdue_filings.length, f.overdue_filings.length > 0)}${tile("Decisions waiting", f.decisions_waiting)}
  </tr></table>
  ${h("Recommendations")}
  <ol style="font-size:13px;margin:4px 0;padding-left:20px">${w.recommendations.map((r) => `<li style="margin-bottom:5px"><b>${esc(r.action)}</b><br><span style="color:#555">${esc(r.owner)} · ${esc(r.by)} · ${esc(r.why)}</span></li>`).join("")}</ol>
  ${h(`Critical problems (${f.critical_problems.length})`)}
  ${li(f.critical_problems.slice(0, 10).map((c) => `<b>${esc(c.market)}</b>: ${esc(c.title)}${c.act_by ? ` <span style="color:#c53030">(act by ${esc(c.act_by)})</span>` : ""}`))}
  ${h(`Money overdue (${f.money_overdue.length})`)}
  ${li(f.money_overdue.slice(0, 10).map((m) => `<b>${esc(m.market)}</b>: ${esc(m.invoice)} ${esc(m.amount)}, ${m.days_late} days late${m.interest > 0 ? ` + interest ${n0(m.interest)}` : ""}`))}
  ${h(`Achieved in the last 24 hours (${f.achieved.length + f.filed_yesterday.length})`)}
  ${li([...f.achieved.map((a) => `${esc(a.market)}: ${esc(a.title)} <span style="color:#666">(${esc(a.by)})</span>`), ...f.filed_yesterday.map((e) => `${esc(e.market)}: filed - ${esc(e.title)}`)].slice(0, 15))}
  ${h(`Added in the last 24 hours (${f.added.length})`)}
  ${li(f.added.slice(0, 15).map((a) => `${esc(a.market)}: ${esc(a.title)} <span style="color:#666">(${esc(a.owner)}${a.due ? `, due ${esc(a.due)}` : ""})</span>`))}
  ${h(`Overdue tasks (${f.overdue_tasks.length})`)}
  ${li(f.overdue_tasks.slice(0, 12).map((a) => `${esc(a.market)}: ${esc(a.title)} <span style="color:#666">(${esc(a.owner)}, due ${esc(String(a.due))})</span>`))}
  ${f.overdue_tasks.length ? `<p style="font-size:12px;color:#555;margin:2px 0">By owner: ${Object.entries(f.overdue_by_owner).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")}</p>` : ""}
  ${h(`Overdue filings (${f.overdue_filings.length})`)}
  ${li(f.overdue_filings.slice(0, 10).map((e) => `${esc(e.market)}: ${esc(e.title)} <span style="color:#666">(due ${esc(e.due)})</span>`))}
  ${w.watch.length ? h("Also worth knowing") + li(w.watch.map(esc)) : ""}
  ${h("What the Hub did overnight")}
  <p style="font-size:12px;color:#444;margin:4px 0">Plans refreshed ${f.hub_overnight.agent_runs["propose:done"] ?? 0} · "Do it" runs ${f.hub_overnight.agent_runs["execute:done"] ?? 0} · email drafts prepared ${f.hub_overnight.email_drafts_prepared} · documents read ${f.hub_overnight.documents_read} (${f.hub_overnight.document_updates_proposed} updates proposed) · emails captured ${f.hub_overnight.emails_captured} (${f.hub_overnight.relevant_emails} relevant) · deadlines verified ${esc(f.deadlines_verified)} · decisions waiting ${f.decisions_waiting}</p>
  <p style="font-size:12px;color:#444;margin:4px 0"><b>AI spend yesterday:</b> US$${f.ai_spend_yesterday.total_usd.toFixed(2)} over ${f.ai_spend_yesterday.calls} calls${f.ai_spend_yesterday.daily_cap_usd ? ` (daily cap US$${f.ai_spend_yesterday.daily_cap_usd})` : ""}${f.ai_spend_yesterday.limit_hit ? ' <span style="color:#c53030">- the account hit its API usage limit</span>' : ""}${f.ai_spend_yesterday.top_jobs.length ? `; most: ${f.ai_spend_yesterday.top_jobs.map(esc).join(", ")}` : ""}. <a href="${site}/ai">AI spend</a></p>
  ${f.closed_by_hub_on_evidence.length || f.tasks_that_look_done_awaiting_a_yes ? `<p style="font-size:12px;color:#444;margin:4px 0"><b>Closed by the Hub on evidence:</b> ${f.closed_by_hub_on_evidence.length ? f.closed_by_hub_on_evidence.map((c) => esc(c.task ?? "")).join("; ") : "none"}${f.tasks_that_look_done_awaiting_a_yes ? ` · ${f.tasks_that_look_done_awaiting_a_yes} more look done and wait for your yes in Decisions` : ""}</p>` : ""}
  ${f.waiting_on_others.external || f.waiting_on_others.internal.length ? `<p style="font-size:12px;color:#444;margin:4px 0"><b>Waiting on others:</b> ${f.waiting_on_others.external} with advisers/partners${f.waiting_on_others.escalate.length ? ` (${f.waiting_on_others.escalate.length} silent after 3 chases: ${f.waiting_on_others.escalate.map((x) => esc(x.who)).join(", ")})` : ""}${f.waiting_on_others.internal.length ? `; waiting on Yo-Chi people: ${f.waiting_on_others.internal.map((x) => `${esc(x.who)} - ${esc(x.for)} (since ${x.since})`).join("; ")}` : ""}. <a href="${site}/waiting">Waiting page</a></p>` : ""}
  ${f.drafts_ready_to_send.total ? `<p style="font-size:12px;color:#444;margin:4px 0"><b>Outbox:</b> ${f.drafts_ready_to_send.total} draft${f.drafts_ready_to_send.total === 1 ? "" : "s"} ready to send (${f.drafts_ready_to_send.chases} chase${f.drafts_ready_to_send.chases === 1 ? "" : "s"}${f.drafts_ready_to_send.older_than_3_days ? `, ${f.drafts_ready_to_send.older_than_3_days} waiting over 3 days` : ""}). <a href="${site}/outbox">Open the Outbox</a></p>` : ""}
  ${f.learned_yesterday.length ? `<p style="font-size:12px;color:#444;margin:4px 0"><b>Learned from yesterday's corrections</b> (now followed on every plan and draft):</p><ul style="font-size:12px;color:#444;margin:0 0 4px 18px;padding:0">${f.learned_yesterday.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
  <p style="font-size:13px;margin-top:12px"><a href="${site}/decisions">Open Decisions</a> · <a href="${site}/board">Board report</a> · <a href="${site}/execute">Execution</a></p>`);
}

export async function sendExecUpdate(db: Db, opts: { force?: boolean; to?: string } = {}) {
  const today = melb();
  if (!opts.force) {
    const { data: sent } = await db.from("sync_log").select("id").eq("job", "exec").eq("ok", true).gte("started_at", new Date(Date.now() - 20 * 3600_000).toISOString()).limit(1);
    if (sent?.length) return { skipped: "already sent today" };
  }
  const { data: log } = await db.from("sync_log").insert({ job: "exec" }).select("id").single();
  try {
    const facts = await gatherExec(db);
    const w = await writeExec(facts);
    const site = process.env.NEXT_PUBLIC_SITE_URL ?? "https://yochi-intl-hub.vercel.app";
    const to = opts.to ?? process.env.EXEC_UPDATE_TO ?? "peterm@yochi.com.au";
    const result = await sendMail(to, `International exec update ${today}: ${w.headline}`, renderExec(facts, w, site));
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: result === "sent", stats: { to, result, status: w.status, recs: w.recommendations.length } }).eq("id", log!.id);
    return { result, to, headline: w.headline };
  } catch (e) {
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: false, error: (e instanceof Error ? e.message : String(e)).slice(0, 500) }).eq("id", log!.id);
    throw e;
  }
}
