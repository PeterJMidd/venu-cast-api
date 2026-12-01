// Regression tests for the Hub's date, money and parsing rules.
// Run: npm test   (no database or network needed)
import { test } from "node:test";
import assert from "node:assert/strict";
import { schedule } from "../lib/obligationverify";
import { royaltyDue, interestFor } from "../lib/lateinterest";
import { certificateDue } from "../lib/whtdates";
import { parseRoyalty } from "../lib/feecheck";
import { CHANGED } from "../lib/knowledgegen";
import { JANINE, sameEmail } from "../lib/emailscan";

// ---- compliance calendar: occurrences are counted from the anchor (month-end safe) ----
test("quarterly from 31 Jan keeps the month end (no drift to the 30th)", () => {
  assert.deepEqual(schedule("2027-01-31", "quarterly", "2027-01-01", "2028-01-31"),
    ["2027-01-31", "2027-04-30", "2027-07-31", "2027-10-31", "2028-01-31"]);
});
test("monthly from 31 Jan clamps each month, then recovers", () => {
  assert.deepEqual(schedule("2027-01-31", "monthly", "2027-01-01", "2027-05-31"),
    ["2027-01-31", "2027-02-28", "2027-03-31", "2027-04-30", "2027-05-31"]);
});
test("monthly over a leap February", () => {
  assert.deepEqual(schedule("2028-01-31", "monthly", "2028-02-01", "2028-03-31"), ["2028-02-29", "2028-03-31"]);
});
test("half-yearly and annual", () => {
  assert.deepEqual(schedule("2026-08-31", "half_yearly", "2026-01-01", "2027-12-31"), ["2026-08-31", "2027-02-28", "2027-08-31"]);
  assert.deepEqual(schedule("2027-06-30", "annual", "2026-01-01", "2029-12-31"), ["2027-06-30", "2028-06-30", "2029-06-30"]);
});
test("weekly steps 7 days and respects the window", () => {
  assert.deepEqual(schedule("2026-11-30", "weekly", "2026-12-01", "2026-12-21"), ["2026-12-07", "2026-12-14", "2026-12-21"]);
});
test("once: only inside the window", () => {
  assert.deepEqual(schedule("2027-03-15", "once", "2027-01-01", "2027-12-31"), ["2027-03-15"]);
  assert.deepEqual(schedule("2027-03-15", "once", "2027-04-01", "2027-12-31"), []);
});
test("anchor in the past: only dates from the window start", () => {
  assert.deepEqual(schedule("2025-01-31", "quarterly", "2026-11-29", "2027-05-01"), ["2027-01-31", "2027-04-30"]);
});

// ---- royalty due dates and late-payment interest ----
test("royalty for a sales month falls due on day N of the next month", () => {
  assert.equal(royaltyDue("2026-10", 15), "2026-11-15");   // Texas / Florida
  assert.equal(royaltyDue("2026-10", 7), "2026-11-07");    // Singapore
  assert.equal(royaltyDue("2026-12", 15), "2027-01-15");   // across the year end
  assert.equal(royaltyDue("2027-01", 31), "2027-02-28");   // clamped to the month end
  assert.equal(royaltyDue("2027-01", 29), "2027-02-28");
});
test("interest: simple, compounded monthly, compounded daily", () => {
  assert.equal(interestFor(1000, 10, "simple", 30), 8.22);            // 1000 x 10% x 30/365
  assert.equal(interestFor(1000, 10, "simple", 365), 100);
  assert.equal(interestFor(1000, 10, "monthly", 365), 104.71);        // (1 + 0.1/12)^12 - 1
  assert.equal(interestFor(1000, 10, "daily", 365), 105.16);          // (1 + 0.1/365)^365 - 1
  assert.equal(interestFor(1000, 10, null, 365), 100);                // unknown method = simple
});
test("interest: nothing when not late, no rate or nothing owed", () => {
  assert.equal(interestFor(1000, 10, "monthly", 0), 0);
  assert.equal(interestFor(1000, 10, "monthly", -5), 0);
  assert.equal(interestFor(1000, 0, "monthly", 30), 0);
  assert.equal(interestFor(0, 10, "monthly", 30), 0);
});
test("interest on the Texas October royalty (USD 25,485.10, 10% compounded monthly, 13 days)", () => {
  const v = interestFor(25485.1, 10, "monthly", 13);
  assert.ok(v > 90 && v < 91, `got ${v}`);  // ~ 25485.10 x ((1+0.1/12)^(13/30.4167) - 1) = 90.4
});

// ---- withholding tax certificates (Singapore S45: 15th of the 2nd month after payment, +14 days) ----
test("certificate due dates", () => {
  assert.equal(certificateDue("2026-10-15"), "2026-12-29");   // S45 15 Dec + 14
  assert.equal(certificateDue("2026-11-30"), "2027-01-29");   // across the year end
  assert.equal(certificateDue("2026-12-01"), "2027-03-01");   // S45 15 Feb + 14 = 1 Mar (non-leap)
  assert.equal(certificateDue("2027-12-01"), "2028-02-29");   // leap year: 15 Feb + 14 = 29 Feb
});

// ---- royalty invoice descriptions ----
test("parse a royalty line: month, outlet, sales, rate", () => {
  const p = parseRoyalty("October 2026 Royalties Notting Hill Gate Net Sales GBP 592,779.40 @ 5%", "2026-11-03");
  assert.deepEqual(p, { period: "2026-10", outlet: "Notting Hill Gate", basis: 592779.4, rate: 5, fx: null });
});
test("parse a royalty line with an FX conversion (SEA)", () => {
  const p = parseRoyalty("September 2026 Royalties CentralWorld Net Sales THB 3,512,000 @ 4% @ 32.45 THB/USD", "2026-10-29");
  assert.equal(p.period, "2026-09");
  assert.equal(p.basis, 3512000);
  assert.equal(p.rate, 4);
  assert.equal(p.fx, 32.45);
});
test("a description without a month falls back to the invoice month", () => {
  assert.equal(parseRoyalty("Royalty adjustment", "2026-11-18").period, "2026-11");
});

// ---- playbook re-check: the "What changed" note is cut out of the page ----
test("What changed section at the end is captured and removable", () => {
  const page = "# EIN\n## Step by step\n1. File 8822-B\n## What changed (2026-11-29)\n- Penalty wording added\n- Address confirmed\n";
  const m = page.match(CHANGED);
  assert.ok(m);
  assert.match(m![1], /Penalty wording added/);
  assert.equal(page.replace(CHANGED, "").trim(), "# EIN\n## Step by step\n1. File 8822-B");
});
test("What changed in the middle stops at the next section", () => {
  const page = "## What changed (2026-11-29)\n- No changes found - every figure re-confirmed.\n## Official sources\n- irs.gov";
  assert.equal(page.match(CHANGED)![1].trim(), "- No changes found - every figure re-confirmed.");
});

// ---- Janine's emails become tasks ----
test("Janine's address is matched exactly", () => {
  assert.ok(JANINE.test("j@etc-etc.com.au"));
  assert.ok(JANINE.test("J@ETC-ETC.COM.AU"));
  assert.ok(!JANINE.test("xj@etc-etc.com.au"));
  assert.ok(!JANINE.test("j@etc-etc.com.au.evil.com"));
});

// ---- Decisions: fee findings that are not decisions ----
import { isFeeNoise } from "../lib/feenoise";
test("fee findings: contingent clauses and interest are noise; real fees are not", () => {
  assert.equal(isFeeNoise({ kind: "new", decision: null, agreement: { amount: null, rate_pct: null, basis: "Audit costs if understated" } }), true);
  assert.equal(isFeeNoise({ kind: "new", decision: null, agreement: { amount: null, rate_pct: 10, basis: "Late payment interest on overdue amounts" } }), true);
  assert.equal(isFeeNoise({ kind: "new", decision: null, agreement: { amount: 250000, rate_pct: null, basis: "Thailand Territory Fee" } }), false);
  assert.equal(isFeeNoise({ kind: "new", decision: null, agreement: { amount: null, rate_pct: 3.5, basis: "Net Revenue of sub-franchised stores" } }), false);
  assert.equal(isFeeNoise({ kind: "difference", decision: null, agreement: { amount: null, rate_pct: 4, basis: "Net Sales" } }), false);
  assert.equal(isFeeNoise({ kind: "match", decision: null }), true);
  assert.equal(isFeeNoise({ kind: "new", decision: "accept by x", agreement: { amount: 1, rate_pct: null } }), true);
});

// ---- compliance findings: labels the first runs could not express ----
import { tidyFinding, type ObFinding } from "../lib/obligationverify";
const finding = (title: string, frequency: string | null): ObFinding => ({ id: "x", obligation_id: null, title, kind: "new", hub: null, decision: null,
  official: { frequency: frequency as never, next_due: null, due_rule: null, authority: null, entity: null, stream: null, entity_facts: null, source_url: null, quote: null, confidence: null, note: null } });
test("weekly items recorded as monthly are corrected", () => {
  const f = finding("Weekly gross receipts report to licensor", "monthly");
  assert.equal(tidyFinding(f), true);
  assert.equal(f.official.frequency, "weekly");
  assert.equal(f.official.owed_by, "partner");
});
test("partner-delivered items are marked as owed to us; our own filings are not", () => {
  const a = finding("Certified annual accounts to licensor", "annual"); tidyFinding(a); assert.equal(a.official.owed_by, "partner");
  const b = finding("Partners' withholding evidence", "monthly"); tidyFinding(b); assert.equal(b.official.owed_by, "partner");
  const c = finding("Form 941 quarterly payroll return", "quarterly"); assert.equal(tidyFinding(c), false); assert.equal(c.official.owed_by, undefined);
  const d = { ...finding("Weekly report", "monthly"), decision: "accept" }; assert.equal(tidyFinding(d), false);
});

// ---- task comments to Asana: tagged people become real Asana mentions ----
import { commentHtml } from "../lib/asanacomments";
test("comment with mentions becomes Asana rich text", () => {
  const h = commentHtml("Peter Middleton", "Thanks @Hollie Wang - can you and @Steven Thompson lodge the S45 by 15 Dec?", [{ gid: "111", name: "Hollie Wang" }, { gid: "222", name: "Steven Thompson" }]);
  assert.equal(h, '<body><strong>[Hub] Peter Middleton:</strong> Thanks <a data-asana-gid="111"/> - can you and <a data-asana-gid="222"/> lodge the S45 by 15 Dec?</body>');
});
test("comment text is escaped and untagged @ text is left alone", () => {
  const h = commentHtml("A&B <x>", "fees < 5% & @nobody", []);
  assert.equal(h, "<body><strong>[Hub] A&amp;B &lt;x&gt;:</strong> fees &lt; 5% &amp; @nobody</body>");
});
test("longer names win over shorter overlapping ones; bad ids are ignored", () => {
  const h = commentHtml("P", "@Ann Lee and @Ann", [{ gid: "1", name: "Ann" }, { gid: "2", name: "Ann Lee" }, { gid: "x<y", name: "Bad" }]);
  assert.equal(h, '<body><strong>[Hub] P:</strong> <a data-asana-gid="2"/> and <a data-asana-gid="1"/></body>');
});

// ---- learning loop: which house rules reach which prompt ----
import { fitRules, decidedAt } from "../lib/learning";
const R = [
  { id: "all", market_id: null, stream: null },
  { id: "sg", market_id: "SG", stream: null },
  { id: "tax", market_id: null, stream: "tax" },
  { id: "sgtax", market_id: "SG", stream: "tax" },
];
test("global rules reach every task; market and stream rules only their own", () => {
  assert.deepEqual(fitRules(R, { marketId: "UK", stream: "statutory" }).map((r) => r.id), ["all"]);
  assert.deepEqual(fitRules(R, { marketId: "SG", stream: "tax" }).map((r) => r.id), ["all", "sg", "tax", "sgtax"]);
  assert.deepEqual(fitRules(R, { marketId: "SG", stream: "agreements" }).map((r) => r.id), ["all", "sg"]);
});
test("email triage sees every market's rules (tagged), document reviews of one market do not", () => {
  assert.equal(fitRules(R, { allMarkets: true }).length, 4);
  assert.deepEqual(fitRules(R, { marketId: null }).map((r) => r.id), ["all", "tax"]);
});
test("decision timestamps are read from the decision text", () => {
  assert.equal(decidedAt("accept (issue raised) by Peter Middleton at 2026-11-29T01:02:03.456Z"), "2026-11-29T01:02:03.456Z");
  assert.equal(decidedAt("keep"), null);
  assert.equal(decidedAt(null), null);
});

// ---- done detection: what the Hub may close on its own ----
import { routeVerdict, needsCheck } from "../lib/donedetect";
test("only clear evidence closes a task; compliance deadlines always ask a person", () => {
  assert.equal(routeVerdict({ verdict: "done", confidence: "high" }, false), "auto_close");
  assert.equal(routeVerdict({ verdict: "done", confidence: "high" }, true), "decision");
  assert.equal(routeVerdict({ verdict: "done", confidence: "medium" }, false), "decision");
  assert.equal(routeVerdict({ verdict: "done", confidence: "low" }, false), "none");
  assert.equal(routeVerdict({ verdict: "partly", confidence: "medium" }, false), "note");
  assert.equal(routeVerdict({ verdict: "not_done", confidence: "high" }, false), "none");
});
test("a task is re-checked only when evidence is newer than the last check", () => {
  assert.equal(needsCheck({ done_checked_at: null, created_at: "2026-11-01" }, "2026-11-20T00:00:00Z"), true);
  assert.equal(needsCheck({ done_checked_at: "2026-11-21T00:00:00Z", created_at: "2026-11-01" }, "2026-11-20T00:00:00Z"), false);
  assert.equal(needsCheck({ done_checked_at: null, created_at: "2026-11-01" }, null), false);
});

// ---- waiting on others: when to chase ----
import { addBusinessDays, chaseGap, firstChase } from "../lib/waits";
test("chase dates skip weekends", () => {
  assert.equal(addBusinessDays("2026-11-27", 1), "2026-11-30");   // Fri -> Mon
  assert.equal(addBusinessDays("2026-11-27", 5), "2026-12-04");   // Fri -> next Fri
  assert.equal(addBusinessDays("2026-11-30", 3), "2026-12-03");
});
test("chase sooner when the task is due soon or late", () => {
  assert.equal(chaseGap("2026-11-29", null), 5);
  assert.equal(chaseGap("2026-11-29", "2026-12-31"), 5);
  assert.equal(chaseGap("2026-11-29", "2026-12-05"), 3);
  assert.equal(chaseGap("2026-11-29", "2026-11-20"), 2);
});
test("a partner is not chased for something it owes before it falls due", () => {
  assert.equal(firstChase("2026-11-29", "2026-11-29", "2026-12-07", true), "2026-12-08");   // SG royalty due 7 Dec
  assert.equal(firstChase("2026-11-29", "2026-11-29", "2027-02-19", false), "2026-12-04");  // adviser work due Feb: normal 5 business days
  assert.equal(firstChase("2026-11-24", "2026-11-29", "2026-12-01", false), "2026-11-27");  // internal: normal gap
});

// ---- outbox: which drafts expire ----
import { isExpired } from "../lib/outbox";
test("drafts expire when their task closes, their wait ends, or after 30 days", () => {
  const live = new Set<string | null>(["c1"]);
  const cut = "2026-10-30T00:00:00Z";
  const d = (id: string, kind: string, task_status: string | null, created_at = "2026-11-28T00:00:00Z") => ({ id, kind, created_at, task_status });
  assert.equal(isExpired(d("t1", "task", "open"), live, cut), false);
  assert.equal(isExpired(d("t2", "task", "done"), live, cut), true);
  assert.equal(isExpired(d("c1", "chase", "open"), live, cut), false);     // its wait is still open
  assert.equal(isExpired(d("c2", "chase", "open"), live, cut), true);      // superseded / wait resolved
  assert.equal(isExpired(d("t3", "task", "open", "2026-10-01T00:00:00Z"), live, cut), true);
});

// ---- tidy-ups: which duplicate survives a merge ----
import { pickKeeper } from "../lib/hygiene";
test("the Asana-linked task survives a merge, then the one with more history, then the older", () => {
  const t = (id: string, asana_gid: string | null, history: number, created_at: string) => ({ id, asana_gid, history, created_at });
  assert.equal(pickKeeper(t("a", null, 9, "2026-01-01"), t("b", "123", 0, "2026-11-01")).id, "b");
  assert.equal(pickKeeper(t("a", "1", 2, "2026-01-01"), t("b", "2", 5, "2026-11-01")).id, "b");
  assert.equal(pickKeeper(t("a", null, 3, "2026-11-01"), t("b", null, 3, "2026-01-01")).id, "b");
});

import { planMerges } from "../lib/proposalmerge";
test("planMerges: repeats fold into the keeper, covered groups go to the task, unknown ids and reuse are dropped", () => {
  const pend = new Set(["p1", "p2", "p3", "p4", "p5", "p6"]);
  const tasks = new Set(["t1"]);
  const ops = planMerges({
    groups: [
      { keep_id: "p1", duplicate_ids: ["p2", "p2", "p1", "zz"], reason: "same" },
      { keep_id: "p2", duplicate_ids: ["p3"], reason: "p2 already used" },
      { keep_id: "p4", duplicate_ids: ["p5"], reason: "covered group" },
    ],
    covered: [{ proposal_id: "p5", task_id: "t1", reason: "task exists" }, { proposal_id: "p6", task_id: "nope", reason: "bad task" }],
  }, pend, tasks);
  const by = Object.fromEntries(ops.map((o) => [o.id, o]));
  assert.equal(by.p2.into_proposal, "p1");
  assert.equal(by.p1, undefined);
  assert.equal(by.p3, undefined);
  assert.equal(by.p4.into_task, "t1");
  assert.equal(by.p5.into_task, "t1");
  assert.equal(by.p6, undefined);
  assert.equal(ops.length, 3);
});

import { keywords, overlap } from "../lib/proposaltriage";
test("proposal triage: keywords keep names and numbers, overlap weights numbers", () => {
  const k = keywords("Confirm Philippines 3rd-year DAU for IR 1157310 by 26 Aug 2027");
  assert.ok(k.includes("philippines") && k.includes("1157310") && k.includes("2027"));
  assert.ok(!k.includes("confirm") && !k.includes("for"));
  assert.equal(overlap(["philippines", "1157310"], "DAU filed for IR 1157310 (Philippines)"), 3);
  assert.equal(overlap(["philippines"], "UK funding"), 0);
});

import { finalRisk, inWindow, worsened } from "../lib/riskradar";
test("risk radar: window, overdue is late, owners told only when it gets worse", () => {
  assert.equal(inWindow({ due_date: "2026-12-15", risk_checked_at: null }, "2026-11-30"), true);
  assert.equal(inWindow({ due_date: "2027-01-31", risk_checked_at: null }, "2026-11-30"), false);
  assert.equal(inWindow({ due_date: null, risk_checked_at: null }, "2026-11-30"), false);
  assert.equal(inWindow({ due_date: "2026-11-01", risk_checked_at: "2026-11-29T22:00:00Z" }, "2026-11-30"), false);   // 9am 30 Nov Melbourne: already rated today
  assert.equal(finalRisk("on_track", "2026-11-20", "2026-11-30"), "late");
  assert.equal(finalRisk("late", "2026-12-20", "2026-11-30"), "at_risk");
  assert.equal(worsened(null, "at_risk"), true);
  assert.equal(worsened("at_risk", "at_risk"), false);
  assert.equal(worsened("late", "at_risk"), false);
  assert.equal(worsened("at_risk", "late"), true);
});

import { loadGrid, overBy, validMove, weekStart } from "../lib/workload";
test("workload: weeks, overload, safe date moves", () => {
  assert.equal(weekStart("2026-12-03"), "2026-11-30");
  assert.equal(weekStart("2026-11-29"), "2026-11-23");   // Sunday belongs to the week before
  const g = loadGrid([{ assignee_id: "h", due_date: "2026-11-20" }, { assignee_id: "h", due_date: "2026-12-01" }, { assignee_id: "h", due_date: "2026-12-08", risk: "at_risk" }, { assignee_id: null, due_date: null }], "2026-11-30");
  assert.deepEqual(g.get("h")!.weeks.slice(0, 2), [1, 1]);
  assert.equal(g.get("h")!.overdue, 1);
  assert.equal(g.get("h")!.atRisk, 1);
  assert.equal(g.get("none")!.open, 1);
  assert.equal(overBy({ overdue: 2, next21: 18 }, 6), 2);
  assert.equal(g.get("h")!.next21, 2);
  assert.equal(validMove("move_date", { due_date: "2026-12-05", deadlineLinked: true }, "2026-12-20", "2026-11-30"), false);
  assert.equal(validMove("move_date", { due_date: "2026-12-05", deadlineLinked: false }, "2026-12-20", "2026-11-30"), true);
  assert.equal(validMove("move_date", { due_date: "2026-12-05", deadlineLinked: false }, "2026-12-01", "2026-11-30"), false);
  assert.equal(validMove("move_date", { due_date: "2026-12-05", deadlineLinked: false }, "2027-03-01", "2026-11-30"), false);
  assert.equal(validMove("move_owner", { due_date: null, deadlineLinked: true }, "", "2026-11-30"), true);
});

import { buildIcs, fold, hashToken, icsText } from "../lib/icsfeed";
test("calendar feed: escaping, 75-octet folding, all-day events", () => {
  assert.equal(icsText("a;b,c\\d\nnext"), "a\\;b\\,c\\\\d\\nnext");
  const long = "SUMMARY:" + "é".repeat(80);
  for (const l of fold(long).split("\r\n")) assert.ok(Buffer.byteLength(l) <= 75);
  assert.equal(fold(long).replace(/\r\n /g, ""), long);
  const ics = buildIcs("Test", [{ uid: "task-1", date: "2026-12-31", summary: "File, return; now", description: "x", url: "https://h/a", category: "Task" }], new Date("2026-11-29T00:00:00Z"));
  assert.ok(ics.includes("DTSTART;VALUE=DATE:20261231\r\nDTEND;VALUE=DATE:20270101"));
  assert.ok(ics.includes("SUMMARY:File\\, return\\; now"));
  assert.ok(ics.startsWith("BEGIN:VCALENDAR\r\n") && ics.endsWith("END:VCALENDAR\r\n"));
  assert.equal(hashToken("abc").length, 64);
});

import { computeMetrics } from "../lib/metrics";
test("trends: daily metrics per market and for the whole business", () => {
  const a = (market_id: string | null, status: string, due_date: string | null, extra: Record<string, unknown> = {}) =>
    ({ market_id, status, due_date, risk: null, assignee_id: "p", created_at: "2026-11-01T00:00:00Z", completed_at: null, ...extra });
  const m = computeMetrics("2026-12-10", {
    actions: [a("SG", "open", "2026-12-01"), a("SG", "open", "2026-12-20", { risk: "at_risk", assignee_id: null }), a(null, "done", null, { completed_at: "2026-12-08T03:00:00Z" }),
      a("UK", "cancelled", "2026-12-01"), a("UK", "open", null, { created_at: "2026-12-09T00:00:00Z" })],
    waits: [{ market_id: "SG" }], proposals: [{ market_id: null }], drafts: [], filings: [{ market_id: "UK" }], money: [],
  });
  const all = m.get("ALL")!, sg = m.get("SG")!, uk = m.get("UK")!;
  assert.equal(all.open, 3); assert.equal(all.overdue, 1); assert.equal(all.at_risk, 1); assert.equal(all.unassigned, 1);
  assert.equal(all.done_7d, 1); assert.equal(all.added_7d, 1); assert.equal(all.proposals_waiting, 1);
  assert.equal(sg.open, 2); assert.equal(sg.waits_open, 1); assert.equal(sg.money_overdue, 0);
  assert.equal(uk.open, 1); assert.equal(uk.overdue, 0); assert.equal(uk.overdue_filings, 1);
});

import { isFolded } from "../lib/docfold";
test("document folding: folded findings leave the queue but never count as a person's decision", () => {
  const d = 'folded: same as "Add Yochi USA Franchising LLC" (Org Chart v6.pdf)';
  assert.equal(isFolded({ decision: d }), true);
  assert.equal(isFolded({ decision: "keep (set aside) by Peter at 2026-11-29T01:00:00Z" }), false);
  assert.equal(isFolded({ decision: null }), false);
  assert.equal(decidedAt(d), null);
});

import { bulkReady } from "../lib/recommend";
test("recommendations: only high-confidence ones are offered for one-click selection", () => {
  assert.equal(bulkReady({ confidence: "high" }), true);
  assert.equal(bulkReady({ confidence: "medium" }), false);
  assert.equal(bulkReady(null), false);
});

import { agreementTable } from "../lib/recoutcome";
test("recommendation agreement: by kind and confidence, with totals", () => {
  const t = agreementTable([
    { source: "document", rec_confidence: "high", agreed: true }, { source: "document", rec_confidence: "high", agreed: true },
    { source: "document", rec_confidence: "medium", agreed: false }, { source: "fee", rec_confidence: "high", agreed: false },
  ]);
  assert.deepEqual(t.get("document|high"), { agreed: 2, total: 2 });
  assert.deepEqual(t.get("document|all"), { agreed: 2, total: 3 });
  assert.deepEqual(t.get("all|high"), { agreed: 2, total: 3 });
  assert.deepEqual(t.get("all|all"), { agreed: 2, total: 4 });
});

import { domainOf, firmFor, keeperOf, sameperson } from "../lib/contacttidy";
test("contact tidy: firm by domain, duplicates, which to keep", () => {
  const firms = [{ id: "ey", email_domains: ["ey.com"] }, { id: "aprio", email_domains: ["aprio.com"] }];
  assert.equal(firmFor("team@th.ey.com", firms), "ey");
  assert.equal(firmFor("adam.tucker@aprio.com", firms), "aprio");
  assert.equal(firmFor("someone@gmail.com", firms), null);
  assert.equal(domainOf("x@gmail.com"), null);
  const c = (id: string, full_name: string, extra: Record<string, unknown> = {}) => ({ id, full_name, organisation: null, email: null, phone: null, role_title: null, country: null,
    handles: null, notes: null, firm_id: null, contact_type: "other", approved: true, created_at: "2026-11-01", ...extra });
  const a = c("1", "Adam (Aprio)", { firm_id: "aprio" }), b = c("2", "Adam Tucker", { firm_id: "aprio", email: "adam.tucker@aprio.com" });
  assert.ok(sameperson(a, b));
  assert.equal(keeperOf(a, b).id, "2");
  assert.equal(sameperson(c("3", "Adam Smith", { firm_id: "aprio" }), b), null);   // two surnames that differ: different people
  assert.ok(sameperson(c("4", "Zoë Sum", { email: "Zoe@x.com" }), c("5", "Z Sum", { email: "zoe@x.com" })));
  assert.equal(sameperson(c("6", "Noel O'Hanlon"), c("7", "Noel Smith")), null);
});

import { unlinkedDomains } from "../lib/firmsuggest";
test("suggested firms: only unlinked people with a firm-like domain", () => {
  const p = (email: string | null, firm_id: string | null = null) => ({ email, firm_id, full_name: "x", organisation: null, role_title: null });
  const m = unlinkedDomains([p("a@nab.com.au"), p("b@nab.com.au"), p("c@gmail.com"), p(null), p("d@aprio.com", "aprio")]);
  assert.deepEqual([...m.keys()], ["nab.com.au"]);
  assert.equal(m.get("nab.com.au")!.length, 2);
});

import { candidateFor, tokensFor } from "../lib/xeromatch";
test("xero supplier matching: distinctive tokens, whole-word short tokens", () => {
  const nab = tokensFor("National Australia Bank", ["nab.com.au"]);
  assert.ok(nab.includes("nab") && nab.includes("national") && !nab.includes("bank"));
  assert.equal(candidateFor(nab, "NAB"), true);
  assert.equal(candidateFor(nab, "Kebab Shop"), false);   // "nab" only as a whole word
  assert.equal(candidateFor(tokensFor("ZICO IP", ["zicoip.com"]), "ZICO Intellectual Property Sdn Bhd"), true);
  assert.equal(candidateFor(tokensFor("Wellers Accountants"), "Wellers Accountants LLP"), true);
});

import { pickProject } from "../lib/asana";
test("asana routing: keyword > market prefix > stream > default", () => {
  const P = (gid: string, o: Partial<{ push_new: boolean; route_keywords: string[]; route_markets: string[]; route_streams: string[] }>) =>
    ({ gid, name: gid, push_new: false, route_keywords: [], route_markets: [], route_streams: [], ...o });
  const ps = [P("tax", { push_new: true }), P("sea", { route_markets: ["SEA"] }), P("jv", { route_streams: ["agreements"] }),
    P("ins", { route_keywords: ["insurance", "d&o"] }), P("ent", { route_streams: ["statutory"] })];
  assert.equal(pickProject({ title: "Florida D&O below the operating agreement", stream: "agreements", market_code: "US-FL" }, ps)!.gid, "ins");
  assert.equal(pickProject({ title: "Confirm share transfer", stream: "agreements", market_code: "SEA-TH" }, ps)!.gid, "sea");
  assert.equal(pickProject({ title: "Sign the GCC MFA", stream: "agreements", market_code: "GCC" }, ps)!.gid, "jv");
  assert.equal(pickProject({ title: "ACRA annual return", stream: "statutory", market_code: "SG" }, ps)!.gid, "ent");
  assert.equal(pickProject({ title: "WHT on royalties", stream: "tax", market_code: "UK" }, ps)!.gid, "tax");
  assert.equal(pickProject({ title: "Discover options", stream: null, market_code: "SEAFOOD" }, ps)!.gid, "tax");   // SEAFOOD is not SEA
});

import { jobStatus, nestedErrors } from "../lib/health";
test("health: job cadence, failures in a row, nested errors", () => {
  const now = Date.parse("2026-11-30T10:00:00Z");
  const h = (finishMinAgo: number, extra: Record<string, unknown> = {}) => ({ cadence_min: 5, last_finish: new Date(now - finishMinAgo * 60000).toISOString(), last_ok: true, failures: 0, last_error: null, last_ok_at: null, ...extra });
  assert.equal(jobStatus(h(3), now).status, "ok");
  assert.equal(jobStatus(h(20), now).status, "fail");                     // 4 cycles missed
  assert.equal(jobStatus(h(3, { last_ok: false, failures: 1, last_error: "x" }), now).status, "warn");
  assert.equal(jobStatus(h(3, { last_ok: false, failures: 2, last_error: "x" }), now).status, "fail");
  assert.equal(jobStatus({ ...h(20 * 60), cadence_min: 1440 }, now).status, "ok");   // daily job, 20 h ago
  assert.equal(jobStatus(null, now).status, "warn");
  assert.deepEqual(nestedErrors({ ran: 2, risk: { error: "timeout" }, done: null }), ["risk: timeout"]);
});

import { proposalRec } from "../lib/decisions-rec";
test("email proposal recommendation comes from the stale check", () => {
  assert.equal(proposalRec({ triage: "resolved", triage_note: "done", triage_email_id: "e1" })!.confidence, "high");
  assert.equal(proposalRec({ triage: "resolved", triage_note: "done", triage_email_id: null })!.confidence, "medium");
  assert.equal(proposalRec({ triage: "current", triage_note: "open", triage_email_id: null })!.action, "accept");
  assert.equal(proposalRec({ triage: "unclear", triage_note: null, triage_email_id: null }), null);
});

import { xmlText } from "../lib/sourcesync";
test("Word fallback: paragraphs become lines, entities decoded", () => {
  const xml = '<w:p><w:r><w:t>Clause 6.13 &amp; OA 1.23</w:t></w:r></w:p><w:p><w:r><w:t>Guarantee</w:t></w:r><w:tab/><w:r><w:t>capped</w:t></w:r></w:p>';
  assert.equal(xmlText(xml, /<\/w:p>/g), "Clause 6.13 & OA 1.23\nGuarantee\tcapped");
});

import { stepsFor, dayStatus, DAILY } from "../lib/stepsplan";
test("morning steps: daily list, packs on the 10th, reviews on the 12th, briefing on Mondays", () => {
  const plain = stepsFor("2026-12-02", ["SG"], ["SG", "UK"]);   // a Wednesday
  assert.deepEqual(plain.map((s) => s.step), DAILY.map((d) => d.step));
  assert.ok(stepsFor("2026-12-10", ["SG", "UK"], []).some((s) => s.step === "pack:UK"));
  const twelfth = stepsFor("2026-12-12", [], ["SG", "UK"]).map((s) => s.step);
  assert.deepEqual(twelfth.slice(-3), ["review:SG", "review:UK", "review:group"]);
  assert.equal(stepsFor("2026-11-30", [], []).at(-1)!.step, "briefing");   // Monday
  assert.equal(stepsFor("2026-11-30", [], []).findIndex((s) => s.step === "learning") < stepsFor("2026-11-30", [], []).findIndex((s) => s.step === "improvement"), true);
});
test("morning steps: a day is judged on its own steps and must finish by 11am", () => {
  const row = (step: string, status: string, run_date = "2026-11-30") => ({ id: 1, run_date, seq: 1, step, status, attempts: 1, started_at: null, finished_at: null, error: status === "failed" ? "boom" : null, stats: null });
  assert.equal(dayStatus([row("learning", "done"), row("tidy", "pending")], "2026-11-30", 9).status, "ok");
  assert.equal(dayStatus([row("learning", "done"), row("tidy", "pending")], "2026-11-30", 11).status, "fail");
  assert.equal(dayStatus([row("learning", "done"), row("tidy", "failed")], "2026-11-30", 9).status, "warn");
  // yesterday's leftovers don't count against today
  assert.equal(dayStatus([row("tidy", "skipped", "2026-11-29"), row("tidy", "done")], "2026-11-30", 12).status, "ok");
  // at 7am, before today's run, yesterday's finished day is fine
  assert.equal(dayStatus([row("tidy", "done", "2026-11-29")], "2026-11-30", 7).status, "ok");
  assert.equal(dayStatus([], "2026-11-30", 7).status, "ok");
  assert.equal(dayStatus([], "2026-11-30", 9).status, "warn");
  assert.equal(dayStatus([row("tidy", "done", "2026-11-29")], "2026-11-30", 10).status, "warn");   // today's never queued
});

// ---- the 1,000-row cap: one request returns at most 1,000 rows (Supabase max_rows), and asking for more is silently
// cut off. A read that needs more must page with selectAll / selectInAll (lib/pages.ts). ----
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { selectAll, selectInAll } from "../lib/pages";

test("no read asks for more than 1,000 rows in one request", () => {
  const files: string[] = [];
  const walk = (d: string) => { for (const f of readdirSync(d)) { const p = join(d, f); if (statSync(p).isDirectory()) walk(p); else if (/\.tsx?$/.test(f)) files.push(p); } };
  for (const d of ["lib", "app", "components"]) walk(d);
  const bad: string[] = [];
  for (const f of files) readFileSync(f, "utf8").split("\n").forEach((l, i) => {
    for (const m of l.matchAll(/\.limit\((\d+)\)|\.range\(0, (\d+)\)/g)) if (Number(m[1] ?? m[2]) > 1000) bad.push(`${f}:${i + 1}`);
  });
  assert.deepEqual(bad, []);
});

test("selectAll pages until a short page; selectInAll pages each id chunk", async () => {
  const rows = Array.from({ length: 2345 }, (_, i) => i);
  const calls: [number, number][] = [];
  const all = await selectAll((a, b) => { calls.push([a, b]); return Promise.resolve({ data: rows.slice(a, b + 1), error: null }); });
  assert.equal(all.length, 2345);
  assert.deepEqual(calls, [[0, 999], [1000, 1999], [2000, 2999]]);
  const ids = Array.from({ length: 400 }, (_, i) => `id${i}`);
  const perId = 5;   // 150 ids x 15 rows = 2,250 rows in one chunk: more than one page
  const got = await selectInAll(ids, (part, a, b) => {
    const r = part.flatMap((id) => Array.from({ length: perId * 3 }, (_, k) => `${id}:${k}`));
    return Promise.resolve({ data: r.slice(a, b + 1), error: null });
  });
  assert.equal(got.length, 400 * perId * 3);
  await assert.rejects(selectAll(() => Promise.resolve({ data: null, error: { message: "boom" } })), /boom/);
});

// ---- failed database calls are recorded (lib/dberrors.ts) ----
import { restTarget, shouldRecord, firstInWindow, summariseErrors, describe as describeErr } from "../lib/dberrors";

test("db errors: which calls are recorded", () => {
  assert.equal(restTarget("https://x.supabase.co/rest/v1/actions?select=id&status=eq.open"), "actions");
  assert.equal(restTarget("https://x.supabase.co/rest/v1/rpc/generate_events"), "rpc/generate_events");
  assert.equal(restTarget("https://x.supabase.co/auth/v1/user"), null);
  assert.equal(shouldRecord("actions", 400, "42703"), true);
  assert.equal(shouldRecord("actions", 406, "PGRST116"), false);   // .single() with no row
  assert.equal(shouldRecord("db_errors", 500, null), false);       // never records itself
  assert.equal(shouldRecord("actions", 200, null), false);
  assert.equal(firstInWindow("k1", 0), true);
  assert.equal(firstInWindow("k1", 60_000), false);
  assert.equal(firstInWindow("k1", 11 * 60_000), true);
});

test("db errors: Health groups them; unique-key clashes alone only warn", () => {
  const e = (target: string, code: string, at = "2026-11-30T00:00:00Z") => ({ at, method: "POST", target, status: 409, code, message: `m ${code}` });
  assert.equal(summariseErrors([]).status, "ok");
  assert.equal(summariseErrors([e("email_items", "23505"), e("email_items", "23505")]).status, "warn");
  const s = summariseErrors([e("a", "42703"), e("b", "42501"), e("c", "23502"), e("a", "42703")]);
  assert.equal(s.status, "fail");
  assert.equal(s.groups[0].n, 2);
  assert.equal(describeErr(s.groups[0]), "write a (x2): m 42703");
});

test("db errors: what a page may report, and who made a request", async () => {
  const { cleanReport, jwtSub } = await import("../lib/dberrors");
  assert.deepEqual(cleanReport({ method: "patch", target: "actions", status: 403, code: "42501", message: "denied", page: "/actions?action=1", extra: "x" }),
    { method: "PATCH", target: "actions", status: 403, code: "42501", message: "denied", page: "/actions" });
  assert.equal(cleanReport({ method: "PUT", target: "actions", status: 400 }), null);          // not a REST verb we use
  assert.equal(cleanReport({ method: "GET", target: "db_errors", status: 400 }), null);       // never about itself
  assert.equal(cleanReport({ method: "GET", target: "a?b=1", status: 400 }), null);           // a table name only
  assert.equal(cleanReport({ method: "GET", target: "actions", status: 200 }), null);         // not a failure
  assert.equal(cleanReport({ method: "GET", target: "actions", status: 400, page: "https://evil" })?.page, null);
  const tok = (o: object) => `Bearer x.${Buffer.from(JSON.stringify(o)).toString("base64url")}.y`;
  assert.equal(jwtSub(tok({ sub: "8c0f8a3e-1111-4222-8333-944455556666" })), "8c0f8a3e-1111-4222-8333-944455556666");
  assert.equal(jwtSub(tok({ sub: "not-a-uuid" })), null);
  assert.equal(jwtSub(null), null);
  const s = summariseErrors([{ at: "2026-11-30T00:00:00Z", method: "PATCH", target: "actions", status: 403, code: "42501", message: "denied", source: "browser", page: "/actions" }]);
  assert.equal(describeErr(s.groups[0]), "update actions (on a page) /actions: denied");
});

test("an email sent to both peterm@ and finance@ is one email, not two", () => {
  const a = { from: "bianca.veli@thebluerock.com.au", subject: "RE: SG dividend WHT", received: "2026-11-30T01:00:00Z" };
  assert.equal(sameEmail(a, { ...a, from: "Bianca.Veli@thebluerock.com.au", received: "2026-11-30T01:00:40Z" }), true);   // the other mailbox's copy
  assert.equal(sameEmail(a, { ...a, received: "2026-11-30T01:10:00Z" }), false);   // a later reply with the same subject
  assert.equal(sameEmail(a, { ...a, from: "stephr@yochi.com.au" }), false);   // someone else on the thread
  assert.equal(sameEmail(a, { ...a, subject: "RE: UK dividend WHT" }), false);
  assert.equal(sameEmail(a, { ...a, received: "" }), false);
});

test("the AI meter reads tokens from plain and streamed responses and prices them", async () => {
  const { usageOf, costOf } = await import("../lib/ai");
  const j = usageOf(JSON.stringify({ model: "claude-opus-5-5", usage: { input_tokens: 1000, output_tokens: 200, cache_read_input_tokens: 5000, cache_creation_input_tokens: 0 } }));
  assert.deepEqual(j, { model: "claude-opus-5-5", usage: { input: 1000, output: 200, cache_read: 5000, cache_write: 0 } });
  const sse = [
    'event: message_start', 'data: {"type":"message_start","message":{"model":"claude-haiku-5-5","usage":{"input_tokens":800,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":300}}}',
    'event: content_block_delta', 'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}',
    'event: message_delta', 'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":450}}', '',
  ].join("\n");
  assert.deepEqual(usageOf(sse), { model: "claude-haiku-5-5", usage: { input: 800, output: 450, cache_read: 0, cache_write: 300 } });
  assert.equal(usageOf('{"type":"error","error":{"message":"limit"}}'), null);   // a failed call: recorded with its error, no tokens
  assert.equal(costOf("claude-opus-5-5", { input: 1e6, output: 1e6, cache_read: 0, cache_write: 0 }), 24);
  assert.equal(costOf("claude-haiku-5-5", { input: 1e6, output: 1e6, cache_read: 0, cache_write: 0 }), 0.6);
});

test("AI spend counts by Melbourne day, not UTC", async () => {
  const { spendByDay, melbDay, jobLabel } = await import("../lib/ai");
  // 1 Dec 2026 06:30 Melbourne (AEDT, UTC+11) is 30 Nov 19:30 UTC
  assert.equal(melbDay("2026-11-30T19:30:00Z"), "2026-12-01");
  assert.equal(melbDay("2026-11-30T12:00:00Z"), "2026-11-30");
  const days = spendByDay([
    { at: "2026-11-30T12:00:00Z", cost_usd: 1.5 }, { at: "2026-11-30T19:30:00Z", cost_usd: "2.25" }, { at: "2026-12-01T05:00:00Z", cost_usd: 0.25 },
  ]);
  assert.deepEqual(days, [{ day: "2026-11-30", cost: 1.5, calls: 1 }, { day: "2026-12-01", cost: 2.5, calls: 2 }]);
  assert.equal(jobLabel("sourcecheck"), "Document first pass");
  assert.equal(jobLabel("something-new"), "something-new");
});

test("refreshing an audit checklist updates the description but never the ticks, and links only known obligations", async () => {
  const { mergeDraft } = await import("../lib/auditchecklist");
  const draft = { area: "tax" as const, title: "Lodge the GST F5 return ", detail: "Quarterly GST return to IRAS", legal_basis: "GST Act s.41", source_url: "https://www.iras.gov.sg/gst",
    authority: "IRAS", entity: "Yochi Asia Pte Ltd", owed_by: "partner" as const, frequency: "quarterly" as const, period: "Q3 2026", due_date: "2026-10-31", evidence: "GST F5 acknowledgement",
    applies: "yes" as const, na_reason: "", confidence: "high" as const, obligation_id: "ob-1" };
  const existing = [{ id: "a1", area: "tax", title: "lodge the gst f5 return" }];
  const r = mergeDraft(existing, draft, new Set(["ob-1"]));
  assert.equal(r.update?.id, "a1");
  assert.equal(r.update?.obligation_id, "ob-1");
  for (const k of ["lodged", "checked", "saved", "saved_url", "notes"]) assert.equal(k in (r.update as object), false, `${k} must not be touched`);
  const n = mergeDraft(existing, { ...draft, title: "Register for GST", obligation_id: "made-up", source_url: "not a link", due_date: "soon" }, new Set(["ob-1"]));
  assert.equal(n.insert?.title, "Register for GST");
  assert.equal(n.insert?.obligation_id, null);
  assert.equal(n.insert?.source_url, null);
  assert.equal(n.insert?.due_date, null);
});
