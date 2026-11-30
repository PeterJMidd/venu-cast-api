// Verify a market's compliance obligations (server only).
// 1. The research agent checks each obligation against the official rules (tax
//    authorities, registries) and our entity's own facts (year end, registration
//    dates, filing frequency assigned to us), and contract items against the
//    executed agreement; it also lists any obligation we are missing.
// 2. A structured extraction turns its notes into one finding per obligation.
// 3. Each finding waits for a decision; accepting re-dates the calendar, keeping
//    any raised task (moved, with a comment saying why).
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { recordOutcome } from "./recoutcome";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import { rulesFor } from "./learning";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;
type Freq = "once" | "weekly" | "monthly" | "quarterly" | "half_yearly" | "annual";

// no nullable fields: the structured-output API allows at most 16 union-typed parameters.
// "" (or "unknown") means not stated; converted to null below.
const S = (d: string) => z.string().describe(`${d}; "" if not stated`);
const Extract = z.object({
  checks: z.array(z.object({
    obligation_id: z.string(),
    applies: z.enum(["yes", "no", "uncertain"]),
    internal: z.boolean().describe("true for an internal Yo-Chi routine (meetings, our own invoicing) with no outside rule"),
    frequency: z.enum(["once", "weekly", "monthly", "quarterly", "half_yearly", "annual", "unknown"]),
    next_due: S("the next due date on or after today, YYYY-MM-DD"),
    due_rule: S("the rule in words"),
    authority: S("who it is lodged with"),
    entity_facts: S("our entity facts used, with where each came from"),
    source_url: S("official source link"),
    quote: S("exact wording of the rule"),
    confidence: z.enum(["high", "medium", "low"]),
    note: S("anything the team must know, e.g. urgent or conflicting facts"),
  })),
  missing: z.array(z.object({
    title: z.string(),
    frequency: z.enum(["once", "weekly", "monthly", "quarterly", "half_yearly", "annual"]),
    owed_by: z.enum(["us", "partner"]).describe("us = a Yo-Chi entity must lodge/do it; partner = the partner owes it to us (we check it arrived)"),
    next_due: S("YYYY-MM-DD"),
    due_rule: S("the rule in words"),
    authority: S("who it is lodged with"),
    entity: S("which of our entities"),
    stream: z.enum(["setup", "agreements", "tax", "accounting", "statutory", "commercial"]),
    source_url: S("official source link"),
    quote: S("exact wording"),
    note: S("context"),
  })),
  notes: S("a short summary: the most urgent points first"),
});
const nz = (v: string | undefined | null) => (v && v.trim() && v !== "unknown" ? v.trim() : null);

export type ObFinding = {
  id: string; obligation_id: string | null; title: string;
  kind: "match" | "difference" | "not_applicable" | "uncertain" | "internal" | "new" | "urgent";
  hub: { frequency: string; next_due: string | null; first_due: string } | null;
  official: { frequency: Freq | null; next_due: string | null; due_rule: string | null; authority: string | null; entity: string | null; stream: string | null; owed_by?: "us" | "partner"; severity?: "critical" | "high" | "medium"; tracked?: string | null;
    entity_facts: string | null; source_url: string | null; quote: string | null; confidence: string | null; note: string | null };
  decision: string | null;
};

const melbToday = () => new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
const isDate = (s: string | null | undefined): s is string => !!s && /^\d{4}-\d{2}-\d{2}$/.test(s) && !Number.isNaN(Date.parse(s));

// the same stepping as intl.generate_events: each occurrence counted from the anchor,
// clamped to the month end (31 Jan quarterly -> 30 Apr, 31 Jul, 31 Oct)
function addMonths(iso: string, n: number) {
  const [y, m, d] = iso.split("-").map(Number);
  const t = new Date(Date.UTC(y, m - 1 + n, 1));
  const last = new Date(Date.UTC(t.getUTCFullYear(), t.getUTCMonth() + 1, 0)).getUTCDate();
  t.setUTCDate(Math.min(d, last));
  return t.toISOString().slice(0, 10);
}
export function schedule(first: string, freq: string, from: string, to: string) {
  const out: string[] = [];
  if (freq === "weekly") {
    for (let k = 0; k < 2000; k++) {
      const d = new Date(Date.parse(first) + k * 7 * 86400_000).toISOString().slice(0, 10);
      if (d > to) break;
      if (d >= from) out.push(d);
    }
    return out;
  }
  const step = freq === "monthly" ? 1 : freq === "quarterly" ? 3 : freq === "half_yearly" ? 6 : freq === "annual" ? 12 : 0;
  if (!step) return first >= from && first <= to ? [first] : [];
  for (let k = 0; k < 1000; k++) {
    const d = addMonths(first, k * step);
    if (d > to) break;
    if (d >= from) out.push(d);
  }
  return out;
}

const Urgent = z.object({
  urgent: z.array(z.object({
    title: z.string().describe("short, specific: what is wrong and the amount/document, e.g. 'UK October royalty INV-0059 (GBP 29,638.97) overdue since 14 Nov'"),
    detail: z.string().describe("what the research found, the evidence, and the next step"),
    severity: z.enum(["critical", "high", "medium"]).describe("critical = penalty/legal exposure or money overdue now; high = due within weeks; medium = needs checking"),
    stream: z.enum(["setup", "agreements", "tax", "accounting", "statutory", "commercial"]),
    due: S("date it must be dealt with, YYYY-MM-DD"),
    tracked: S("the exact title of the open issue below that already covers it"),
  })),
});

// Problems the research found that are not deadlines (overdue money, unpaid tax,
// filings that may be missed): proposed as Issues, checked against the open issues log.
export async function extractUrgent(db: Db, runId: string) {
  const { data: run } = await db.from("obligation_verifications").select("id,market_id,research,notes,findings").eq("id", runId).single();
  const text = String(run?.research || run?.notes || "");
  if (!run || text.length < 100) return 0;
  let q = db.from("issues").select("title").neq("status", "resolved");
  q = run.market_id ? q.eq("market_id", run.market_id) : q.is("market_id", null);
  const { data: open } = await q.limit(100);
  const res = await claude("obligationverify").beta.messages.parse({
    model: modelFor("obligationverify"), max_tokens: 8000, ...fallbackFor(modelFor("obligationverify")),
    output_config: { effort: "low", format: betaZodOutputFormat(Urgent) },
    messages: [{ role: "user", content: `From this compliance research, list every URGENT problem that needs someone to act and is not simply a calendar date: money overdue to us or by us, tax not withheld or not paid, filings that may already be late, registrations missing, elections with a cut-off, conflicting records that change a deadline. One item per problem; merge duplicates. Skip routine future deadlines, and skip notes about the Hub's own records (wrong or missing Hub dates and obligations are handled separately). Facts only from the text.

OPEN ISSUES ALREADY IN THE LOG (set "tracked" when one already covers the problem):
${(open ?? []).map((i) => `- ${i.title}`).join("\n") || "(none)"}

RESEARCH:
${text.slice(0, 120000)}` }],
  });
  const items = res.parsed_output?.urgent ?? [];
  const findings = ((run.findings ?? []) as ObFinding[]).filter((f) => f.kind !== "urgent" || f.decision);
  for (const u of items) findings.push({ id: crypto.randomUUID(), obligation_id: null, title: u.title, kind: "urgent", hub: null, decision: null,
    official: { frequency: null, next_due: isDate(u.due) ? u.due : null, due_rule: null, authority: null, entity: null, stream: u.stream, severity: u.severity,
      tracked: nz(u.tracked), entity_facts: null, source_url: null, quote: null, confidence: null, note: u.detail } });
  await db.from("obligation_verifications").update({ findings }).eq("id", runId);
  return items.length;
}

export async function verifyObligations(db: Db, runId: string, opts: { reuseNotes?: boolean } = {}) {
  const { data: run } = await db.from("obligation_verifications").select("*").eq("id", runId).single();
  if (!run) return;
  await db.from("obligation_verifications").update({ status: "running", started_at: new Date().toISOString() }).eq("id", runId);
  try {
    const today = melbToday();
    const { data: m } = run.market_id
      ? await db.from("markets").select("id,code,name,partner_name,entities,structure,sharepoint_folder,currency").eq("id", run.market_id).single()
      : { data: null };
    let q = db.from("obligations").select("id,title,description,frequency,first_due,entity,authority,stream,owner_text,due_rule").eq("is_active", true);
    q = run.market_id ? q.eq("market_id", run.market_id) : q.is("market_id", null);
    const { data: obs } = await q.order("title");
    if (!obs?.length) throw new Error("No active obligations for this market");
    const { data: evs } = await db.from("events").select("obligation_id,starts_on").in("obligation_id", obs.map((o) => o.id)).gte("starts_on", today).order("starts_on");
    const nextOf = (id: string) => evs?.find((e) => e.obligation_id === id)?.starts_on ?? null;
    const { data: fees } = run.market_id ? await db.from("fee_terms").select("fee_type,rate_pct,currency,due_rule,clause_ref,verified").eq("market_id", run.market_id) : { data: [] };

    const { data: allMarkets } = await db.from("markets").select("id");
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const list = obs.map((o) => `- [${o.id}] ${o.title} | ${o.frequency}, next in the Hub ${nextOf(o.id) ?? "none"} (anchor ${o.first_due}) | entity: ${o.entity ?? "?"} | authority: ${o.authority ?? "internal"}${o.description ? ` | ${o.description.slice(0, 200)}` : ""}`).join("\n");
    const houseRules = await rulesFor(db, ["compliance", "general"], { marketId: run.market_id });
    const notes = opts.reuseNotes && (run.research || run.notes) ? String(run.research || run.notes) : await agentLoop(`${houseRules}Verify the compliance calendar for ${m ? `${m.name} (${m.code}); partner ${m.partner_name ?? "?"}; structure ${m.structure ?? "?"}; entities ${m.entities ?? "?"}; SharePoint folder 1.International Confidential/${m.sharepoint_folder ?? ""}` : "Yo-Chi group (Australian entities: Yochi IP Pty Ltd and the group's international obligations)"}. Today is ${today}.
The Hub's obligations (dates were taken from a plan and have never been checked):
${list}
${fees?.length ? `Fee terms on file (contract dates come from the executed agreement): ${JSON.stringify(fees)}` : ""}

For EACH obligation:
1. Statutory items: find the official rule with web_search on the authority's own site (IRS, state revenue departments, Delaware Division of Corporations, Sunbiz, Texas Comptroller, HMRC, Companies House, IRAS, ACRA, ATO). Quote it.
2. Work out OUR entity's facts that set the date: financial year end, incorporation / registration date, VAT/GST filing period assigned, payroll or sales-tax filing frequency assigned. Use search_sharepoint and read_document (registration certificates, ACRA/Companies House profiles, tax registration letters, accounts), search_hub, and the data lake (Xero organisation financial year) - and search_emails if available. Say where each fact came from.
3. Contract items (royalties, partner invoices, reports): check the due date against the executed agreement's clause. Internal routines (P&L meetings, our own invoicing runs) have no outside rule - mark them internal.
4. Give: does it apply to us (yes / no / uncertain), frequency, the next due date on or after ${today}, the rule in words, the source link and quote, the entity facts used, and your confidence.
Then list any obligation this market's entities clearly have that is NOT in the list (frequencies: once, weekly, monthly, quarterly, half_yearly, annual; say whether WE must do it or the PARTNER owes it to us) (e.g. US BOI/FinCEN, FBAR, state sales-tax or payroll filings, UK PAYE/confirmation, SG GST/CPF, Australian TP / CbC / foreign-income items), with the same details.
Facts only; say "could not confirm" rather than guessing.`,
      "ask", { run: null, action: null, visibleMarkets: run.market_id ? [run.market_id] : (allMarkets ?? []).map((x) => x.id), isAdmin: true, marketCode: m?.code ?? null, sources }, steps, db, { maxTokens: 32000, model: modelFor("research"), job: "research" });
    if (notes.length < 400) throw new Error("The research ran out of steps before reporting. Try again.");
    await db.from("obligation_verifications").update({ research: notes.slice(0, 200000) }).eq("id", runId);  // kept even if the extraction fails

    const client = claude("obligationverify");
    const res = await client.beta.messages.parse({
      model: modelFor("obligationverify"),
      max_tokens: 16000,
      ...fallbackFor(modelFor("obligationverify")),
      output_config: { effort: "low", format: betaZodOutputFormat(Extract) },
      messages: [{ role: "user", content: `Turn these research notes into structured checks: one per obligation id listed below (use the ids exactly; if the notes say nothing about one, applies "uncertain", confidence "low"), plus any missing obligations. Dates as YYYY-MM-DD. Use only what the notes state.

OBLIGATION IDS:
${obs.map((o) => `${o.id} = ${o.title}`).join("\n")}

NOTES:
${notes}

SOURCES: ${JSON.stringify(sources.filter((s) => s.url).slice(0, 40))}` }],
    });
    const x = res.parsed_output;
    if (!x) throw new Error("Could not read the research notes");

    const findings: ObFinding[] = [];
    for (const o of obs) {
      const c = x.checks.find((k) => k.obligation_id === o.id);
      const hubNext = nextOf(o.id);
      const official = {
        frequency: (nz(c?.frequency) as Freq | null), next_due: isDate(c?.next_due) ? c!.next_due : null, due_rule: nz(c?.due_rule), authority: nz(c?.authority) ?? o.authority,
        entity: o.entity, stream: o.stream, entity_facts: nz(c?.entity_facts), source_url: nz(c?.source_url), quote: nz(c?.quote),
        confidence: c?.confidence ?? "low", note: c ? nz(c.note) : "Not covered by the research.",
      };
      const kind: ObFinding["kind"] = !c ? "uncertain" : c.internal ? "internal" : c.applies === "no" ? "not_applicable"
        : c.applies === "uncertain" || !official.next_due || !official.frequency ? "uncertain"
        : official.frequency === o.frequency && hubNext && Math.abs(Date.parse(hubNext) - Date.parse(official.next_due)) <= 2 * 86400_000 ? "match" : "difference";
      findings.push({ id: crypto.randomUUID(), obligation_id: o.id, title: o.title, kind, hub: { frequency: o.frequency, next_due: hubNext, first_due: o.first_due }, official, decision: null });
    }
    for (const n of x.missing) {
      if (obs.some((o) => o.title.toLowerCase() === n.title.toLowerCase())) continue;
      findings.push({ id: crypto.randomUUID(), obligation_id: null, title: n.title, kind: "new", hub: null, decision: null,
        official: { frequency: n.frequency, next_due: isDate(n.next_due) ? n.next_due : null, due_rule: nz(n.due_rule), authority: nz(n.authority), entity: nz(n.entity), stream: n.stream, owed_by: n.owed_by,
          entity_facts: null, source_url: nz(n.source_url), quote: nz(n.quote), confidence: null, note: nz(n.note) } });
    }
    await db.from("obligation_verifications").update({ status: "done", error: null, findings, notes: nz(x.notes), finished_at: new Date().toISOString() }).eq("id", runId);
    await extractUrgent(db, runId).catch((e) => console.error("[obverify] urgent extraction", e instanceof Error ? e.message : e));
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);
    await db.from("obligation_verifications").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", runId);
  }
}

// Move an obligation's future calendar onto its corrected schedule. Open deadlines
// with no task are replaced; a deadline that already has a task keeps it - the task
// moves to the nearest new date with a comment saying why.
async function redate(db: Db, obligationId: string, why: string) {
  const today = melbToday();
  const { data: o } = await db.from("obligations").select("id,title,frequency,first_due").eq("id", obligationId).single();
  if (!o) return { moved: 0 };
  const horizon = addMonths(today, 15);
  const wanted = new Set(schedule(o.first_due, o.frequency, addMonths(today, -2), horizon));
  const { data: old } = await db.from("events").select("id,starts_on,action_id,status,document_id").eq("obligation_id", o.id).gte("starts_on", today).eq("status", "open");
  const stale = (old ?? []).filter((e) => !wanted.has(e.starts_on));
  for (const e of stale.filter((s) => !s.action_id && !s.document_id)) await db.from("events").delete().eq("id", e.id);
  await db.rpc("generate_events", { p_months: 15 });
  let moved = 0;
  for (const e of stale.filter((s) => s.action_id || s.document_id)) {
    const { data: cands } = await db.from("events").select("id,starts_on,action_id").eq("obligation_id", o.id).is("action_id", null).gte("starts_on", today);
    const target = (cands ?? []).filter((c) => wanted.has(c.starts_on))
      .sort((a, b) => Math.abs(Date.parse(a.starts_on) - Date.parse(e.starts_on)) - Math.abs(Date.parse(b.starts_on) - Date.parse(e.starts_on)))[0];
    if (!target) continue;
    await db.from("events").delete().eq("id", target.id);
    await db.from("events").update({ starts_on: target.starts_on }).eq("id", e.id);
    if (e.action_id) {
      await db.from("actions").update({ due_date: target.starts_on, sync_dirty: true }).eq("id", e.action_id);
      await db.from("comments").insert({ action_id: e.action_id, author_text: "Hub compliance check",
        body: `Due date corrected from ${e.starts_on} to ${target.starts_on}. ${why}` });
    }
    moved++;
  }
  return { moved };
}

// Apply a decision on one finding.
//  accept: difference -> correct the obligation and re-date the calendar; match -> mark verified;
//          not_applicable -> retire it (open deadlines marked not required); new -> add it.
//  keep:   leave the Hub as it is (a match is still marked verified).
export type ObEdit = { frequency?: Freq; next_due?: string; owed_by?: "us" | "partner" };
export async function decideObligation(db: Db, runId: string, findingId: string, decision: "accept" | "keep", who: string, edit: ObEdit = {}) {
  const { data: run } = await db.from("obligation_verifications").select("*").eq("id", runId).single();
  if (!run) throw new Error("Verification not found");
  const findings = run.findings as ObFinding[];
  const f = findings.find((x) => x.id === findingId);
  if (!f) throw new Error("Finding not found");
  if (f.decision) throw new Error("Already decided");
  const now = new Date().toISOString();
  // the reviewer may correct the frequency, date or who owes it before accepting
  if (edit.frequency && ["once", "weekly", "monthly", "quarterly", "half_yearly", "annual"].includes(edit.frequency)) f.official.frequency = edit.frequency;
  if (edit.next_due && isDate(edit.next_due)) f.official.next_due = edit.next_due;
  if (edit.owed_by === "us" || edit.owed_by === "partner") f.official.owed_by = edit.owed_by;
  // an unconfirmed item becomes a correction once the reviewer supplies the date
  if (f.kind === "uncertain" && decision === "accept" && f.obligation_id && isDate(edit.next_due) && f.official.frequency) f.kind = "difference";
  const o = f.official;
  const evidence = { verified_at: now, verified_by: who, needs_verification: false, source_url: o.source_url, source_quote: o.quote?.slice(0, 2000) ?? null,
    entity_facts: o.entity_facts, ...(o.due_rule ? { due_rule: o.due_rule } : {}) };
  const why = `${o.due_rule ?? ""}${o.source_url ? ` Source: ${o.source_url}` : ""}`.trim();
  let result = "";
  if (decision === "accept") {
    if (f.kind === "difference" && f.obligation_id && o.next_due && o.frequency) {
      await db.from("obligations").update({ ...evidence, frequency: o.frequency, first_due: o.next_due, ...(o.authority ? { authority: o.authority } : {}), ...(o.owed_by ? { owed_by: o.owed_by } : {}) }).eq("id", f.obligation_id);
      result = `re-dated, ${(await redate(db, f.obligation_id, why)).moved} task(s) moved`;
    } else if ((f.kind === "match" || f.kind === "internal") && f.obligation_id) {
      await db.from("obligations").update(evidence).eq("id", f.obligation_id);
      result = "confirmed";
    } else if (f.kind === "not_applicable" && f.obligation_id) {
      await db.from("obligations").update({ ...evidence, is_active: false }).eq("id", f.obligation_id);
      const { data: open } = await db.from("events").select("id,action_id,document_id").eq("obligation_id", f.obligation_id).gte("starts_on", melbToday()).eq("status", "open");
      for (const e of open ?? []) {
        if (e.action_id || e.document_id) await db.from("events").update({ status: "not_required" }).eq("id", e.id);
        else await db.from("events").delete().eq("id", e.id);
      }
      result = "retired";
    } else if (f.kind === "new" && o.frequency && o.next_due) {
      const { data: ins } = await db.from("obligations").insert({ market_id: run.market_id, stream: ["setup", "agreements", "tax", "accounting", "statutory", "commercial"].includes(o.stream ?? "") ? o.stream : "statutory",
        title: f.title, frequency: o.frequency, first_due: o.next_due, authority: o.authority, entity: o.entity, owed_by: o.owed_by ?? "us", ...evidence }).select("id").single();
      if (ins) { await db.rpc("generate_events", { p_months: 15 }); f.obligation_id = ins.id; }
      result = "added";
    } else if (f.kind === "urgent") {
      const ref = `ov:${runId}:${f.id}`;
      await db.from("issues").upsert({ source_ref: ref, market_id: run.market_id, stream: o.stream ?? "statutory", title: f.title.slice(0, 300),
        description: `${o.note ?? ""}${o.next_due ? `

Act by: ${o.next_due}` : ""}

Found by the compliance check on ${new Date(run.created_at).toLocaleDateString("en-AU", { timeZone: "Australia/Melbourne", day: "numeric", month: "short", year: "numeric" })}.`,
        severity: o.severity ?? "high", raised_by: `Compliance check (accepted by ${who})` }, { onConflict: "source_ref" });
      result = "raised as an issue";
    } else throw new Error("This finding has no confirmed date to apply - keep the Hub's, or check it with the adviser");
  } else {
    if (f.kind === "match" && f.obligation_id) await db.from("obligations").update(evidence).eq("id", f.obligation_id);
    result = "kept";
  }
  await recordOutcome(db, { source: f.kind === "urgent" ? "urgent" : "compliance", item_ref: `${runId}:${findingId}`, market_id: run.market_id, title: f.title,
    rec: (f as { rec?: { action?: string } }).rec, decision, who });
  f.decision = `${decision} (${result}) by ${who} at ${now}`;
  await db.from("obligation_verifications").update({ findings }).eq("id", runId);
  return result;
}

// Labels the first runs could not express: weekly items recorded as monthly, and items
// the partner owes us recorded as ours. Applied to undecided findings in place.
export function tidyFinding(f: ObFinding): boolean {
  if (f.decision || !["new", "difference", "uncertain"].includes(f.kind)) return false;
  let changed = false;
  if (/\bweekly\b/i.test(f.title) && f.official.frequency !== "weekly") { f.official.frequency = "weekly"; changed = true; }
  if (!f.official.owed_by && /(\bto (the )?(licensor|franchisor|yochi ip|members)\b|\bpartners?'|\bpartner delivers\b|\bevidence (of|to)\b)/i.test(f.title)) {
    f.official.owed_by = "partner"; changed = true;
  }
  return changed;
}

const Dates = z.object({
  items: z.array(z.object({
    finding_id: z.string(),
    frequency: z.enum(["once", "weekly", "monthly", "quarterly", "half_yearly", "annual", "unknown"]),
    next_due: S("next due date on or after today, YYYY-MM-DD; for a one-off with no legal date, the sensible deadline you recommend"),
    due_rule: S("the rule in words"),
    source_url: S("official source or our document"),
    quote: S("exact wording"),
    confidence: z.enum(["high", "medium", "low"]),
    note: S("how the date was worked out, and anything to check"),
  })),
});

// Find dates for the findings in a run that came back without one ("missing" obligations
// and "could not confirm"), so they can be decided in one click. Updates the run in place.
export async function fillDates(db: Db, runId: string) {
  const { data: run } = await db.from("obligation_verifications").select("*").eq("id", runId).single();
  if (!run) return { tidied: 0, dated: 0 };
  const findings = (run.findings ?? []) as ObFinding[];
  const tidied = findings.filter(tidyFinding).length;
  const todo = findings.filter((f) => !f.decision && ["new", "uncertain"].includes(f.kind) && (!f.official.next_due || !f.official.frequency));
  let dated = 0;
  if (todo.length) {
    const today = melbToday();
    const { data: m } = run.market_id ? await db.from("markets").select("id,code,name,entities,sharepoint_folder").eq("id", run.market_id).single() : { data: null };
    const { data: allMarkets } = await db.from("markets").select("id");
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const notes = await agentLoop(`For ${m ? `${m.name} (${m.code}; entities ${m.entities ?? "?"})` : "the Yo-Chi group (Australian entities)"}, find the due date of each obligation below. Today is ${today}.
For each: the official rule (web_search on the authority's own site, or the clause in our agreement via search_sharepoint / read_document), our entity's facts that set the date (year end, registration date, filing frequency), the frequency, and the next due date on or after today. For a one-off with no legal date, give the deadline you recommend and say why. Quote sources. Say "could not confirm" rather than guess.

${todo.map((f) => `- [${f.id}] ${f.title}${f.official.note ? ` (context: ${f.official.note.slice(0, 200)})` : ""}`).join("\n")}`,
      "ask", { run: null, action: null, visibleMarkets: run.market_id ? [run.market_id] : (allMarkets ?? []).map((x) => x.id), isAdmin: true, marketCode: m?.code ?? null, sources }, steps, db, { maxTokens: 32000, model: modelFor("research"), job: "research" });
    const res = await claude("obligationverify").beta.messages.parse({
      model: modelFor("obligationverify"), max_tokens: 8000, ...fallbackFor(modelFor("obligationverify")),
      output_config: { effort: "low", format: betaZodOutputFormat(Dates) },
      messages: [{ role: "user", content: `Turn these notes into one item per id below (use the ids exactly; frequency "unknown" and next_due "" where the notes could not confirm). Dates YYYY-MM-DD. Only what the notes state.\n\nIDS:\n${todo.map((f) => `${f.id} = ${f.title}`).join("\n")}\n\nNOTES:\n${notes}` }],
    });
    for (const it of res.parsed_output?.items ?? []) {
      const f = findings.find((x) => x.id === it.finding_id);
      if (!f || !isDate(it.next_due) || it.frequency === "unknown") continue;
      f.official = { ...f.official, frequency: it.frequency, next_due: it.next_due, due_rule: nz(it.due_rule) ?? f.official.due_rule,
        source_url: nz(it.source_url) ?? f.official.source_url, quote: nz(it.quote) ?? f.official.quote, confidence: it.confidence,
        note: [nz(it.note), f.official.note].filter(Boolean).join(" | ").slice(0, 2000) };
      if (f.kind === "uncertain" && f.obligation_id && it.confidence !== "low") f.kind = "difference";
      tidyFinding(f);
      dated++;
    }
  }
  if (tidied || dated) await db.from("obligation_verifications").update({ findings }).eq("id", runId);
  return { tidied, dated, asked: todo.length };
}

// queued runs, two at a time (the agents cron calls this too)
export async function processObligationQueue(db: Db, n = 2) {
  const { data: next } = await db.from("obligation_verifications").select("id").eq("status", "queued").order("created_at").limit(n);
  const claimed: string[] = [];
  for (const r of next ?? []) {
    const { data: ok } = await db.from("obligation_verifications").update({ status: "running", started_at: new Date().toISOString() }).eq("id", r.id).eq("status", "queued").select("id");
    if (ok?.length) claimed.push(r.id);
  }
  await Promise.all(claimed.map((id) => verifyObligations(db, id)));
  return claimed.length;
}
