import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { actionRow, esc, sendMail, wrap } from "@/lib/mail";
import { sbAdmin } from "@/lib/supabase/server";
import { runAgent } from "@/lib/agent";
import { signedInIds } from "@/lib/people";
import { runFeeCheck } from "@/lib/feecheck";
import { computeInterest } from "@/lib/lateinterest";
import { runRecharges } from "@/lib/recharges";
import { runWht } from "@/lib/wht";
import { refreshFirms } from "@/lib/firms";
import { findDuplicates } from "@/lib/contacttidy";
import { suggestFirms } from "@/lib/firmsuggest";
import { suggestXeroNames } from "@/lib/xeromatch";
import { findPartnerContacts } from "@/lib/partnercontacts";
import { inventorySources } from "@/lib/sourcesync";
import { summariseDecisions } from "@/lib/decisioncount";
import { queueRefreshes } from "@/lib/knowledgegen";
import { runDailyImprovement } from "@/lib/dailyimprove";
import { runLearning } from "@/lib/learning";
import { chaseWaits } from "@/lib/waits";
import { expireDrafts } from "@/lib/outbox";
import { findTidyUps } from "@/lib/hygiene";
import { proposeOwners, proposeRebalance } from "@/lib/workload";
import { foldFindings } from "@/lib/docfold";
import { recommendChecks, recommendContacts, recommendFindings } from "@/lib/recommend";
import { mergeProposals } from "@/lib/proposalmerge";
import { triageProposals } from "@/lib/proposaltriage";
import { buildPack } from "@/lib/pnl";
import { generateBriefing, mondayOf } from "@/lib/briefing";
import { buildGroupReview, buildMarketReview, reviewableMarkets } from "@/lib/review";

export const fetchCache = "force-no-store";
export const maxDuration = 800;
export const dynamic = "force-dynamic";

// 07:30 Melbourne (scheduled 20:30 UTC):
//  1. roll recurring obligations forward into calendar events
//  2. raise an action for each obligation entering its lead window
//  3. send every opted-in person their daily digest
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const db = sbAdmin();
  const { data: log } = await db.from("sync_log").insert({ job: "daily" }).select("id").single();
  const stats = { events: 0, actions_raised: 0, digests: 0, routines: 0, fee_problems: 0, recharges_aged: 0 };
  try {
    const { data: n } = await db.rpc("generate_events", { p_months: 15 });
    stats.events = Number(n ?? 0);

    // 2. obligations coming due -> actions (once per event)
    const today = new Date();
    const iso = (d: Date) => d.toISOString().slice(0, 10);
    const { data: due } = await db.from("events")
      .select("id, title, starts_on, market_id, obligation_id, obligations(stream, lead_days, owner_id, owner_text, description, frequency, owed_by)")
      .is("action_id", null).not("obligation_id", "is", null)
      .gte("starts_on", iso(today)).lte("starts_on", iso(new Date(today.getTime() + 45 * 86400_000)));
    type Ev = { id: string; title: string; starts_on: string; market_id: string | null;
      obligations: { stream: string; lead_days: number; owner_id: string | null; owner_text: string | null; description: string | null; frequency: string; owed_by: string } | null };
    for (const e of (due ?? []) as unknown as Ev[]) {
      const o = e.obligations;
      if (!o || o.frequency === "weekly") continue;   // weekly items stay on the calendar, no task each week
      const days = (new Date(e.starts_on).getTime() - today.getTime()) / 86400_000;
      if (days > o.lead_days) continue;
      const { data: a } = await db.from("actions").insert({
        title: o.owed_by === "partner" ? `Check received: ${e.title}` : e.title, description: o.description, market_id: e.market_id, stream: o.stream, due_date: e.starts_on,
        assignee_id: o.owner_id, assignee_text: o.owner_id ? null : o.owner_text, source: "system", sync_dirty: false,
      }).select("id").single();
      if (a) {
        await db.from("events").update({ action_id: a.id }).eq("id", e.id);
        stats.actions_raised++;
      }
    }

    // 2b. fee & royalty check (plain arithmetic over the lake; raises / clears issues)
    try {
      const fc = await runFeeCheck(db);
      stats.fee_problems = fc.problems;
      await computeInterest(db);   // days late + interest on unpaid fee and royalty invoices
    } catch (e) {
      console.error("[daily] fee check failed", e instanceof Error ? e.message : e);
    }
    // 2c. recharges: costs paid on a market's behalf vs recharged
    try {
      const rc = await runRecharges(db);
      stats.recharges_aged = rc.aged;
    } catch (e) {
      console.error("[daily] recharges check failed", e instanceof Error ? e.message : e);
    }
    // 2e. firms register: fees from Xero, email frequency
    try {
      await refreshFirms(db);
      (stats as Record<string, number>).contact_merges_proposed = await findDuplicates(db);
      (stats as Record<string, number>).xero_names_suggested = (await suggestXeroNames(db).catch((e) => { console.error("[daily] xero names", e); return { proposed: 0 }; })).proposed;
      (stats as Record<string, number>).firms_suggested = (await suggestFirms(db).catch((e) => { console.error("[daily] suggest firms", e); return { proposed: 0 }; })).proposed;
      await findPartnerContacts(db);   // partner invoice/finance contacts -> suggested contacts
      await inventorySources(db).catch((e) => console.error("[daily] source inventory", e instanceof Error ? e.message : e));   // SharePoint: new and changed files queue for review
    } catch (e) {
      console.error("[daily] firms refresh failed", e instanceof Error ? e.message : e);
    }
    // 2d. withholding tax certificates and claims
    try {
      await runWht(db);
    } catch (e) {
      console.error("[daily] WHT check failed", e instanceof Error ? e.message : e);
    }

    // 2c. P&L packs: on the 10th, build last month's pack (with commentary) for
    //     every market that has a P&L source. Weekly briefing every Monday.
    //     (The cron fires 20:30 UTC = 07:30 Melbourne the next day.)
    const mel = new Date(Date.now() + 11 * 3600_000);
    if (mel.getUTCDate() === 10) {
      const last = new Date(Date.UTC(mel.getUTCFullYear(), mel.getUTCMonth() - 1, 1)).toISOString().slice(0, 7);
      const { data: srcMarkets } = await db.from("markets").select("id").not("sales_source", "is", null);
      for (const sm of srcMarkets ?? []) {
        try { await buildPack(db, sm.id, last, null, true); } catch (e) { console.error("[daily] pnl pack", e instanceof Error ? e.message : e); }
      }
    }
    // monthly reviews on the 12th (after the P&L packs on the 10th): each market, then the group
    if (mel.getUTCDate() === 12) {
      const last = new Date(Date.UTC(mel.getUTCFullYear(), mel.getUTCMonth() - 1, 1)).toISOString().slice(0, 7);
      for (const rm of await reviewableMarkets(db)) {
        try { await buildMarketReview(db, rm.id, last, null); } catch (e) { console.error("[daily] review", rm.code, e instanceof Error ? e.message : e); }
      }
      try { await buildGroupReview(db, last, null); } catch (e) { console.error("[daily] group review", e instanceof Error ? e.message : e); }
    }
    if (mel.getUTCDay() === 1) {
      try { await generateBriefing(db, mondayOf(mel)); } catch (e) { console.error("[daily] briefing", e instanceof Error ? e.message : e); }
    }

    // 3. routines that are due (max 6 a day; each posts its result as an update)
    const todayStr = iso(today);
    const { data: dueRoutines } = await db.from("routines").select("*").eq("is_active", true).lte("next_run_on", todayStr).limit(6);
    for (const r of dueRoutines ?? []) {
      const { data: run } = await db.from("agent_runs")
        .insert({ action_id: r.action_id, mode: "routine", question: r.instruction, created_by: r.created_by }).select("id").single();
      if (!run) continue;
      await runAgent(db, run.id);
      const { data: done } = await db.from("agent_runs").select("output,status").eq("id", run.id).single();
      if (done?.status === "done" && done.output)
        await db.from("comments").insert({ action_id: r.action_id, author_text: `Routine: ${r.name}`, body: done.output });
      const next = new Date(today);
      if (r.cadence === "daily") next.setDate(next.getDate() + 1);
      else if (r.cadence === "weekly") next.setDate(next.getDate() + 7);
      else if (r.cadence === "monthly") next.setMonth(next.getMonth() + 1);
      else next.setMonth(next.getMonth() + 3);
      await db.from("routines").update({ last_run_at: new Date().toISOString(), next_run_on: iso(next) }).eq("id", r.id);
      stats.routines++;
    }

    // 3b. self-updating playbooks: completed actions with real work behind them
    //     (updates or agent runs) are written up into the knowledge base (max 4/day)
    const since2 = new Date(today.getTime() - 3 * 86400_000).toISOString();
    const { data: closed } = await db.from("actions").select("id,created_by,assignee_id")
      .eq("status", "done").is("learned_at", null).gte("completed_at", since2).limit(20);
    let lessons = 0;
    for (const a of closed ?? []) {
      if (lessons >= 4) break;
      const [{ count: nComments }, { count: nRuns }] = await Promise.all([
        db.from("comments").select("id", { count: "exact", head: true }).eq("action_id", a.id),
        db.from("agent_runs").select("id", { count: "exact", head: true }).eq("action_id", a.id).eq("status", "done"),
      ]);
      await db.from("actions").update({ learned_at: new Date().toISOString() }).eq("id", a.id);
      if (!nComments && !nRuns) continue;
      const { data: run } = await db.from("agent_runs").insert({ action_id: a.id, mode: "lesson", created_by: a.assignee_id ?? a.created_by }).select("id").single();
      if (run) { await runAgent(db, run.id); lessons++; }
    }
    (stats as Record<string, number>).lessons = lessons;

    // 3c. playbooks past their review date are re-checked against current sources
    //     (one a day; the agents cron does the work)
    (stats as Record<string, number>).rechecks = await queueRefreshes(db, { max: 1 });

    // 3d. daily improvement: refresh plans where something changed, and "Do it" on tasks due soon
    //     (runs as Peter, the Hub admin; drafts only, nothing is sent)
    // learn from yesterday's corrections first, so today's refreshed plans already follow the new rules
    try {
      const lr = await runLearning(db);
      (stats as Record<string, number>).rules_learned = lr.new_rules;
    } catch (e) {
      console.error("[daily] learning", e instanceof Error ? e.message : e);
    }
    // task tidy-ups (duplicates, wrong market, missing stream/date, owner outside the team split) -> Decisions
    try {
      (stats as Record<string, number>).tidy_ups = (await findTidyUps(db)).proposed;
      // then workload: overloaded people's tasks moved / re-dated, placeholder owners replaced (proposals only)
      (stats as Record<string, number>).workload_moves = (await proposeRebalance(db)).proposed;
      (stats as Record<string, number>).owners_proposed = (await proposeOwners(db)).proposed;
    } catch (e) {
      console.error("[daily] tidy-ups", e instanceof Error ? e.message : e);
    }
    // the same work raised in several emails: fold repeat proposals into one, and into tasks that already cover them
    try {
      const pm = await mergeProposals(db);
      (stats as Record<string, number>).proposals_folded = pm.into_proposal + pm.into_task;
      // then flag the ones later email shows were already dealt with (flags only - a person clears them)
      (stats as Record<string, number>).proposals_resolved_flag = (await triageProposals(db, { limit: 60 })).resolved;
    } catch (e) {
      console.error("[daily] proposal merge", e instanceof Error ? e.message : e);
    }
    // document findings: fold repeats (versions / copies of the same document) and ones the Hub already covers
    try {
      const df = await foldFindings(db);
      (stats as Record<string, number>).doc_findings_folded = df.into_finding + df.into_hub;
      // then a recommendation on each new finding and suggested contact (shown in Decisions; nothing applied)
      (stats as Record<string, number>).recommendations = (await recommendFindings(db, { limit: 200 })).checked + (await recommendContacts(db)).checked
        + (await recommendChecks(db)).checked;
    } catch (e) {
      console.error("[daily] doc fold", e instanceof Error ? e.message : e);
    }
    // chase drafts for advisers / partners that have gone quiet (drafts only - never sent)
    try {
      (stats as Record<string, number>).drafts_expired = await expireDrafts(db);
      const ch = await chaseWaits(db);
      (stats as Record<string, number>).chase_drafts = ch.drafts;
      (stats as Record<string, number>).waits_escalated = ch.escalated;
    } catch (e) {
      console.error("[daily] chases", e instanceof Error ? e.message : e);
    }
    try {
      const { data: admin } = await db.from("profiles").select("id").eq("role", "admin").eq("is_active", true).order("created_at").limit(1).maybeSingle();
      const di = await runDailyImprovement(db, admin?.id ?? null);
      (stats as Record<string, number>).plans_refreshed = di.refreshed;
      (stats as Record<string, number>).tasks_progressed = di.progressed;
    } catch (e) {
      console.error("[daily] improvement", e instanceof Error ? e.message : e);
    }

    // 4. digests (only to people who have signed in at least once)
    const active = await signedInIds(db);
    const { data: people } = await db.from("profiles").select("*").eq("is_active", true).eq("digest_opt_in", true);
    const { data: markets } = await db.from("markets").select("id,name,code,rag,stage,next_milestone").eq("is_active", true).eq("confirmed", true).order("sort");
    const { data: access } = await db.from("market_access").select("*");
    const { data: open } = await db.from("actions").select("id,title,due_date,market_id,assignee_id,status,requested_by,created_at")
      .not("status", "in", "(done,cancelled)").limit(5000);
    const name = (id: string | null) => markets?.find((m) => m.id === id)?.name ?? "Group-wide";
    const todayIso = iso(today);
    const in7 = iso(new Date(today.getTime() + 7 * 86400_000));
    const since = new Date(today.getTime() - 86400_000).toISOString();
    // money to collect (admins only): overdue fee invoices, aged recharges, overdue recharge invoices
    const [{ data: lateFees }, { data: rcs }] = await Promise.all([
      db.from("fee_invoices").select("invoice_number,market_id,currency,outstanding,due_date,days_late,interest_accrued").gt("outstanding", 0).gt("days_late", 0),
      db.from("recharge_summary").select("market_id,label,unrecovered,aged_60,overdue_invoices,overdue_amount"),
    ]);
    const moneyRows = [
      ...(lateFees ?? []).map((f) => `${esc(name(f.market_id))}: ${esc(f.invoice_number)} unpaid, ${esc(f.currency ?? "")} ${Math.round(Number(f.outstanding)).toLocaleString("en-AU")}, ${f.days_late} days late${Number(f.interest_accrued) > 0 ? ` + interest ${Math.round(Number(f.interest_accrued)).toLocaleString("en-AU")}` : ""}`),
      ...(rcs ?? []).filter((r) => Number(r.aged_60) >= 5000).map((r) => `${esc(r.market_id ? name(r.market_id) : "Yochi IP")}: AUD ${Math.round(Number(r.aged_60)).toLocaleString("en-AU")} of costs not recharged after 60 days`),
      ...(rcs ?? []).filter((r) => r.overdue_invoices > 0).map((r) => `${esc(r.market_id ? name(r.market_id) : "Yochi IP")}: ${r.overdue_invoices} recharge invoice${r.overdue_invoices === 1 ? "" : "s"} overdue (${Math.round(Number(r.overdue_amount)).toLocaleString("en-AU")})`),
    ];
    // waiting for a decision (admins): the count and the critical problems the compliance checks found
    const dec = await summariseDecisions(db).catch(() => null);
    const crit = (dec?.urgent ?? []).filter((u) => u.severity === "critical");
    const hub = process.env.NEXT_PUBLIC_SITE_URL ?? "https://yochi-intl-hub.vercel.app";
    const decisionBlock = dec && dec.total
      ? `<p style="font-size:13px;font-weight:600;margin:14px 0 4px">Waiting for your decision: ${dec.total} (<a href="${hub}/decisions">open Decisions</a>)</p>${crit.length
        ? `<ul style="font-size:12px;margin:0;padding-left:18px">${crit.slice(0, 10).map((u) => `<li><b>${esc(name(u.market_id))}</b>: ${esc(u.title)}${u.act_by ? ` (act by ${u.act_by})` : ""}</li>`).join("")}</ul>` : ""}`
      : "";
    const moneyBlock = moneyRows.length
      ? `<p style="font-size:13px;font-weight:600;margin:14px 0 4px">Money to collect (${moneyRows.length})</p><ul style="font-size:12px;margin:0;padding-left:18px">${moneyRows.slice(0, 20).map((r) => `<li>${r}</li>`).join("")}</ul>`
      : "";

    for (const p of people ?? []) {
      if (!active.has(p.id)) continue;
      const visible = new Set(p.role === "admin" || p.all_markets ? (markets ?? []).map((m) => m.id)
        : (access ?? []).filter((a) => a.user_id === p.id).map((a) => a.market_id));
      const canSee = (mid: string | null) => mid === null || visible.has(mid);
      const mine = (open ?? []).filter((a) => a.assignee_id === p.id);
      const late = mine.filter((a) => a.due_date && a.due_date < todayIso);
      const week = mine.filter((a) => a.due_date && a.due_date >= todayIso && a.due_date <= in7);
      const fresh = mine.filter((a) => a.created_at >= since);
      const allLate = (open ?? []).filter((a) => canSee(a.market_id) && a.due_date && a.due_date < todayIso && a.assignee_id !== p.id);
      const theirMarkets = (markets ?? []).filter((m) => visible.has(m.id));
      if (!mine.length && !allLate.length) continue;

      const block = (title: string, list: typeof mine, red = false) =>
        list.length ? `<p style="font-size:13px;font-weight:600;margin:14px 0 4px">${esc(title)} (${list.length})</p><table>${
          list.slice(0, 25).map((a) => actionRow({ ...a, market: name(a.market_id) }, red)).join("")}</table>` : "";
      const snapshot = theirMarkets.length
        ? `<p style="font-size:13px;font-weight:600;margin:14px 0 4px">Markets</p><table>${theirMarkets.map((m) => {
            const lateN = (open ?? []).filter((a) => a.market_id === m.id && a.due_date && a.due_date < todayIso).length;
            const dot = { green: "#10b981", amber: "#f59e0b", red: "#ef4444" }[m.rag as string] ?? "#999";
            return `<tr><td style="padding:2px 6px 2px 0"><span style="color:${dot}">●</span></td><td style="font-size:12px;padding:2px 8px 2px 0">${esc(m.name)}</td>
              <td style="font-size:11px;color:#666">${esc(m.stage.replace("_", " "))}${lateN ? ` · <b style="color:#c00">${lateN} late</b>` : ""}${m.next_milestone ? ` · next: ${esc(m.next_milestone)}` : ""}</td></tr>`;
          }).join("")}</table>` : "";

      const html = wrap(`Good morning${p.full_name ? `, ${p.full_name.split(" ")[0]}` : ""} — what needs doing`,
        block("Overdue — yours", late, true) + block("Due in the next 7 days — yours", week) + block("New for you since yesterday", fresh) +
        block("Overdue across your markets (others)", allLate.slice(0, 15), true) + (p.role === "admin" ? decisionBlock + moneyBlock : "") + snapshot);
      try {
        await sendMail(p.email, `International Hub: ${late.length} overdue, ${week.length} due this week`, html);
        stats.digests++;
      } catch (e) {
        console.error("digest", p.email, e);
      }
    }
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: true, stats }).eq("id", log!.id);
    await heartbeat(db, "daily", { ok: true, stats });
    return NextResponse.json({ ok: true, stats });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: false, error: msg, stats }).eq("id", log!.id);
    await heartbeat(db, "daily", { ok: false, error: msg, stats });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
