import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { actionRow, esc, sendMail, wrap } from "@/lib/mail";
import { sbAdmin } from "@/lib/supabase/server";
import { signedInIds } from "@/lib/people";
import { runFeeCheck } from "@/lib/feecheck";
import { computeInterest } from "@/lib/lateinterest";
import { runRecharges } from "@/lib/recharges";
import { runWht } from "@/lib/wht";
import { summariseDecisions } from "@/lib/decisioncount";
import { planDay } from "@/lib/dailysteps";
import { selectAll } from "@/lib/pages";

export const fetchCache = "force-no-store";
export const maxDuration = 800;
export const dynamic = "force-dynamic";

// 07:30 Melbourne (scheduled 20:30 UTC; 06:30 in winter):
//  1. roll recurring obligations forward into calendar events
//  2. raise an action for each obligation entering its lead window; fee, interest, recharge and WHT checks
//  3. queue the day's heavy steps (lib/dailysteps.ts - run by /api/cron/steps)
//  4. send every opted-in person their daily digest
export async function GET(req: Request) {
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const db = sbAdmin();
  const { data: log } = await db.from("sync_log").insert({ job: "daily" }).select("id").single();
  const stats = { events: 0, actions_raised: 0, digests: 0, fee_problems: 0, recharges_aged: 0 };
  // a sub-check that fails is caught (the rest still runs) but still counts: the run is recorded as failed, so Health
  // and the 7am update show it
  const errors: string[] = [];
  const fail = (what: string, e: unknown) => { const m = e instanceof Error ? e.message : String(e); console.error(`[daily] ${what}`, m); errors.push(`${what}: ${m}`.slice(0, 300)); };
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
      fail("fee check", e);
    }
    // 2c. recharges: costs paid on a market's behalf vs recharged
    try {
      const rc = await runRecharges(db);
      stats.recharges_aged = rc.aged;
    } catch (e) {
      fail("recharges check", e);
    }
    // 2d. withholding tax certificates and claims
    try {
      await runWht(db);
    } catch (e) {
      fail("WHT check", e);
    }

    // 3. the heavy work (SharePoint, firms, learning, tidy-ups, folds, recommendations, chases, routines, playbooks,
    //    plan refreshes, and the monthly packs / reviews and weekly briefing) is queued as steps that /api/cron/steps
    //    runs one at a time - together they take longer than one request's 800-second limit
    try {
      (stats as Record<string, number>).steps_queued = await planDay(db);
    } catch (e) {
      fail("queueing the morning steps", e);
    }

    // 4. digests (only to people who have signed in at least once)
    const active = await signedInIds(db);
    const { data: people } = await db.from("profiles").select("*").eq("is_active", true).eq("digest_opt_in", true);
    const { data: markets } = await db.from("markets").select("id,name,code,rag,stage,next_milestone").eq("is_active", true).eq("confirmed", true).order("sort");
    const { data: access } = await db.from("market_access").select("*");
    const open = await selectAll((a, b) => db.from("actions").select("id,title,due_date,market_id,assignee_id,status,requested_by,created_at")
      .not("status", "in", "(done,cancelled)").order("id").range(a, b));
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
        fail("digest", e);
      }
    }
    const ok = errors.length === 0;
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok, stats, ...(ok ? {} : { error: errors.join(" | ").slice(0, 2000) }) }).eq("id", log!.id);
    await heartbeat(db, "daily", { ok, error: ok ? null : errors.join(" | "), stats });
    return NextResponse.json({ ok, stats, errors });
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    await db.from("sync_log").update({ finished_at: new Date().toISOString(), ok: false, error: msg, stats }).eq("id", log!.id);
    await heartbeat(db, "daily", { ok: false, error: msg, stats });
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}
