// Market audit checklist (server only). For one market (or the group), the research agent works out what the law
// requires of OUR entities there - tax, company law, payroll and employment, accounting and audit, licences and
// regulatory, agreements - and a structured extraction turns that into tick-box items (intl.audit_items):
// LODGED / CHECKED / SAVED in SharePoint. People tick; the Hub only drafts the list and suggests the saved copy.
//   researchAudit:    research (Haiku look-ups: official sites + our SharePoint for entity facts) -> items (Sonnet)
//   matchEvidence:    for items not yet saved, the likeliest file in the market's SharePoint folder (Haiku) -> suggestion
//   processAuditQueue: the agents cron works queued runs one at a time (each run respects the AI cap)
import { claude, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import { rulesFor } from "./learning";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
export const AREAS = ["tax", "company", "payroll", "accounting", "regulatory", "agreements"] as const;
export type Area = (typeof AREAS)[number];
export const AREA_LABEL: Record<Area, string> = {
  tax: "Tax", company: "Company law", payroll: "Payroll & employment", accounting: "Accounting & audit",
  regulatory: "Licences & regulatory", agreements: "Agreements",
};
const FREQ = ["once", "monthly", "quarterly", "half_yearly", "annual", "ongoing"] as const;
const melbToday = () => new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
const isDate = (s: unknown): s is string => typeof s === "string" && /^\d{4}-\d{2}-\d{2}$/.test(s);
const nz = (s: unknown) => (typeof s === "string" && s.trim() ? s.trim() : null);

const Items = z.object({
  items: z.array(z.object({
    area: z.enum(AREAS),
    title: z.string().describe("short imperative name of the requirement, e.g. 'Lodge the GST F5 return', 'File the annual return with ACRA'"),
    detail: z.string().describe("what has to be done, by when, in plain words (1-3 sentences)"),
    legal_basis: z.string().describe("the law or rule, quoted briefly with section; \"\" if none (contract or good practice)"),
    source_url: z.string().describe("official source link; \"\" if none"),
    authority: z.string().describe("who it is lodged with or owed to: IRAS, HMRC, IRS, ACRA, Companies House, the partner, internal"),
    entity: z.string().describe("which of our legal entities it applies to"),
    owed_by: z.enum(["us", "partner"]).describe("us = our entity must do it; partner = the JV partner / franchisee does it and we must check it was done"),
    frequency: z.enum(FREQ),
    period: z.string().describe("the CURRENT period the tick should cover, e.g. 'FY2026', 'Year ending 30-Jun-2026', 'Nov-26', 'Q3 2026', 'On incorporation', 'Ongoing'"),
    due_date: z.string().describe("due date for that period YYYY-MM-DD; \"\" if not known"),
    evidence: z.string().describe("the copy that must be saved in SharePoint to prove it, e.g. 'IRAS acknowledgement of Form C-S', 'signed audited accounts'"),
    applies: z.enum(["yes", "uncertain", "na"]).describe("yes = applies to our entity; uncertain = depends on facts not found; na = checked and does not apply"),
    na_reason: z.string().describe("why it does not apply or what decides it; \"\" if applies"),
    confidence: z.enum(["high", "medium", "low"]),
    obligation_id: z.string().describe("the id of the matching obligation in the Hub's compliance register, copied exactly; \"\" if none"),
  })),
});
export type AuditDraft = z.infer<typeof Items>["items"][number];

// pure (tested): merge a drafted item into what the market already has - never touches the ticks, notes or saved copy
export function mergeDraft(existing: { id: string; area: string; title: string }[], d: AuditDraft, obligationIds: Set<string>) {
  const key = (a: string, t: string) => `${a}|${t.trim().toLowerCase()}`;
  const hit = existing.find((e) => key(e.area, e.title) === key(d.area, d.title));
  const row = {
    area: d.area, title: d.title.trim().slice(0, 200), detail: nz(d.detail), legal_basis: nz(d.legal_basis), source_url: nz(d.source_url)?.startsWith("http") ? nz(d.source_url) : null,
    authority: nz(d.authority), entity: nz(d.entity), owed_by: d.owed_by, frequency: d.frequency, period: nz(d.period), due_date: isDate(d.due_date) ? d.due_date : null,
    evidence: nz(d.evidence), applies: d.applies, na_reason: nz(d.na_reason), confidence: d.confidence,
    obligation_id: obligationIds.has(d.obligation_id) ? d.obligation_id : null,
  };
  return hit ? { update: { id: hit.id, ...row } } : { insert: row };
}

export async function researchAudit(db: Db, runId: string) {
  const { data: run } = await db.from("audit_runs").select("*").eq("id", runId).single();
  if (!run) return null;
  await db.from("audit_runs").update({ status: "running", started_at: new Date().toISOString(), error: null }).eq("id", runId);
  try {
    const today = melbToday();
    const { data: m } = run.market_id
      ? await db.from("markets").select("id,code,name,stage,partner_name,structure,yochi_share,entities,currency,sharepoint_folder,summary").eq("id", run.market_id).single()
      : { data: null };
    let oq = db.from("obligations").select("id,title,frequency,authority,entity,owed_by").eq("is_active", true);
    oq = run.market_id ? oq.eq("market_id", run.market_id) : oq.is("market_id", null);
    const { data: obs } = await oq;
    let eq = db.from("audit_items").select("id,area,title");
    eq = run.market_id ? eq.eq("market_id", run.market_id) : eq.is("market_id", null);
    const { data: existing } = await eq;
    const { data: allMarkets } = await db.from("markets").select("id");
    const who = m
      ? `${m.name} (${m.code}). Stage: ${m.stage}. Structure: ${m.structure ?? "?"}; Yo-Chi share ${m.yochi_share ?? "?"}%; partner ${m.partner_name ?? "none"}. Entities: ${m.entities ?? "not recorded"}. Currency ${m.currency ?? "?"}. SharePoint folder: 1.International Confidential/${m.sharepoint_folder ?? ""}. ${m.summary ?? ""}`
      : "the Yo-Chi GROUP's Australian entities (Yochi IP Pty Ltd as franchisor / licensor, Yochi Pty Ltd as shareholder, Embrace the Chi) - ONLY their obligations that arise from the international business: withholding tax credits and FITO claims, foreign income in the Australian return, transfer pricing (related-party royalties, recharges, local file / CbC if applicable), foreign subsidiaries and JV interests (CFC / FIF, ASIC and ATO disclosures), board approvals for overseas investments, intercompany agreements";
    const houseRules = await rulesFor(db, ["compliance", "general"], { marketId: run.market_id, allMarkets: !run.market_id });
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const notes = await agentLoop(`${houseRules}Build an AUDIT CHECKLIST of everything the law requires of our entities for ${who}. Today is ${today}.

Cover six areas: TAX (income tax / corporate returns, indirect tax - GST / VAT / sales tax, withholding on royalties and fees we receive or pay, tax registrations), COMPANY LAW (annual returns / confirmation statements, registers, registered office and agent, director and beneficial-ownership filings, AGM or written resolutions, licences to trade), PAYROLL & EMPLOYMENT (payroll tax / withholding, social security and pension contributions, employer registrations, work visas, minimum-wage and award rules - only if the entity employs people), ACCOUNTING & AUDIT (statutory accounts, audit or audit exemption, filing of accounts, financial year end), LICENCES & REGULATORY (food business / health licences, signage, data protection registration, anti-money-laundering or beneficial-ownership regimes like US BOI/FinCEN), AGREEMENTS (what our executed agreements require: royalty reports, audit rights, insurance certificates, annual business plans, minimum-performance tests).

1. Find OUR facts first with search_sharepoint and read_document: each entity's registration / incorporation date, financial year end, tax registrations (GST/VAT/EIN/sales tax), whether it has employees, and what the executed agreement requires. Say "not found" rather than guessing.
2. For each requirement find the official rule with web_search on the authority's own site and quote it briefly with the link.
3. Say whether WE must do it or the PARTNER does it (and we must check it was done), how often, the CURRENT period to check and its due date, and exactly which document proves it was done (what to save in SharePoint).
4. Requirements that clearly do not apply (e.g. no employees -> no payroll) can be listed once as not applicable with the reason.
The Hub's compliance register already holds these obligations for this market (reuse their wording; quote their ids so they can be linked):
${(obs ?? []).map((o) => `- [${o.id}] ${o.title} | ${o.frequency} | ${o.authority ?? ""} | ${o.entity ?? ""} | owed by ${o.owed_by ?? "us"}`).join("\n") || "- none yet"}
Items already on this checklist (keep their wording when the same requirement comes up): ${(existing ?? []).map((e) => `${e.area}: ${e.title}`).join("; ") || "none"}.
Facts only. Be complete but practical: what an auditor would ask to see.`,
      "ask", { run: null, action: null, visibleMarkets: run.market_id ? [run.market_id] : (allMarkets ?? []).map((x) => x.id), isAdmin: true, marketCode: m?.code ?? null, sources },
      steps, db, { maxTokens: 64000, model: modelFor("research"), job: "research", effort: "medium" });
    if (notes.length < 400) throw new Error("The research ran out of steps before reporting. Try again.");
    await db.from("audit_runs").update({ research: notes.slice(0, 200000) }).eq("id", runId);

    const msg = await claude("auditchecklist").beta.messages.stream({
      model: modelFor("auditchecklist"), max_tokens: 32000,
      output_config: { effort: "medium", format: betaZodOutputFormat(Items) },
      messages: [{ role: "user", content: `Turn these research notes on ${m ? `${m.name} (${m.code})` : "the Yo-Chi group's international obligations"} into audit checklist items: one item per distinct requirement, grouped by area, the most important first within each area. Today is ${today}.
Copy obligation ids exactly from this list when an item is the same requirement (else ""):
${(obs ?? []).map((o) => `${o.id} = ${o.title}`).join("\n") || "(none)"}
Keep the wording of these existing items when the requirement is the same: ${(existing ?? []).map((e) => `${e.area}: ${e.title}`).join("; ") || "none"}.
Do not invent facts the notes do not support: use applies "uncertain" and confidence "low" where the notes could not confirm.

NOTES:
${notes}

SOURCES: ${JSON.stringify(sources.filter((s) => s.url).slice(0, 60))}` }],
    }).finalMessage();
    if (msg.stop_reason === "max_tokens") throw new Error("The checklist was longer than the output limit and was cut off");
    const raw = msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("");
    const x = Items.parse(JSON.parse(raw));

    const ids = new Set((obs ?? []).map((o) => o.id));
    let added = 0, updated = 0;
    const known = [...(existing ?? [])];
    for (const [i, d] of x.items.entries()) {
      if (!d.title.trim()) continue;
      const r = mergeDraft(known, d, ids);
      if (r.update) {
        const { id, ...row } = r.update;
        const { error } = await db.from("audit_items").update({ ...row, run_id: runId }).eq("id", id);
        if (!error) updated++;
      } else if (r.insert) {
        const { data: ins, error } = await db.from("audit_items").insert({ ...r.insert, market_id: run.market_id, run_id: runId, source: "research", sort: 100 + i }).select("id,area,title").single();
        if (!error && ins) { added++; known.push(ins); }
      }
    }
    await db.from("audit_runs").update({ status: "done", added, updated, finished_at: new Date().toISOString() }).eq("id", runId);
    const matched = await matchEvidence(db, run.market_id).catch(() => 0);
    return { added, updated, matched };
  } catch (e) {
    await db.from("audit_runs").update({ status: "failed", error: (e instanceof Error ? e.message : String(e)).slice(0, 1000), finished_at: new Date().toISOString() }).eq("id", runId);
    return null;
  }
}

const Match = z.object({
  matches: z.array(z.object({
    item_id: z.string(),
    file_id: z.string().describe("the id of the file that is the saved copy for this item's CURRENT period, copied exactly; \"\" if no file clearly is"),
    reason: z.string().describe("one short line: why this file is the evidence"),
  })),
});

// For each item not yet ticked SAVED, the file in the market's SharePoint folder most likely to be its saved copy.
// Only a suggestion: the person ticks SAVED (the link is filled in from the suggestion) after opening it.
export async function matchEvidence(db: Db, marketId: string | null) {
  let iq = db.from("audit_items").select("id,area,title,entity,period,evidence,authority").eq("saved", false).neq("applies", "na");
  iq = marketId ? iq.eq("market_id", marketId) : iq.is("market_id", null);
  const { data: items } = await iq;
  if (!items?.length) return 0;
  const files = await selectAll<{ item_id: string; path: string; name: string; modified_at: string | null; web_url: string | null }>((a, b) => {
    let q = db.from("source_files").select("item_id,path,name,modified_at,web_url").is("deleted_at", null);
    q = marketId ? q.eq("market_id", marketId) : q.is("market_id", null);
    return q.order("item_id").range(a, b) as never;
  });
  const usable = files.filter((f) => !/^_to_delete\//i.test(f.path) && !/\.(png|jpe?g|heic|mov|mp4|zip)$/i.test(f.name));
  if (!usable.length) return 0;
  const listing = usable.map((f) => `${f.item_id} | ${f.path} | modified ${String(f.modified_at ?? "").slice(0, 10)}`).join("\n").slice(0, 300000);
  let suggested = 0;
  for (let i = 0; i < items.length; i += 40) {
    const batch = items.slice(i, i + 40);
    const res = await claude("auditmatch").beta.messages.parse({
      model: modelFor("auditmatch"), max_tokens: 8000,
      output_config: { effort: "low", format: betaZodOutputFormat(Match) },
      messages: [{ role: "user", content: `Match each checklist item to the SharePoint file that is its saved evidence for the period shown, by folder and file name. Only a clear match (right document type, right entity, right period); otherwise file_id "". One result per item.

ITEMS:
${batch.map((it) => `${it.id} | ${it.area} | ${it.title} | entity ${it.entity ?? "?"} | period ${it.period ?? "?"} | evidence: ${it.evidence ?? "?"}`).join("\n")}

FILES (id | path | modified):
${listing}` }],
    });
    for (const mt of res.parsed_output?.matches ?? []) {
      const f = usable.find((x) => x.item_id === mt.file_id);
      if (!f || !batch.some((b) => b.id === mt.item_id)) continue;
      await db.from("audit_items").update({ suggested_url: f.web_url, suggested_name: f.path, suggested_reason: nz(mt.reason)?.slice(0, 300) ?? null }).eq("id", mt.item_id);
      suggested++;
    }
  }
  return suggested;
}

// queue a research run for a market (null = group), unless one is already waiting or running
export async function queueAudit(db: Db, marketId: string | null, userId: string | null) {
  let q = db.from("audit_runs").select("id").in("status", ["queued", "running"]);
  q = marketId ? q.eq("market_id", marketId) : q.is("market_id", null);
  const { data: busy } = await q.limit(1);
  if (busy?.length) return { queued: false, run_id: busy[0].id };
  const { data } = await db.from("audit_runs").insert({ market_id: marketId, created_by: userId }).select("id").single();
  return { queued: true, run_id: data?.id ?? null };
}

// the agents cron: one run at a time (a run that was cut off is failed after 20 minutes so the next can start)
export async function processAuditQueue(db: Db) {
  const stale = new Date(Date.now() - 20 * 60_000).toISOString();
  await db.from("audit_runs").update({ status: "failed", error: "Timed out", finished_at: new Date().toISOString() }).eq("status", "running").lt("started_at", stale);
  const { count } = await db.from("audit_runs").select("id", { count: "exact", head: true }).eq("status", "running");
  if (count) return 0;
  const { data: next } = await db.from("audit_runs").select("id").eq("status", "queued").order("created_at").limit(1);
  if (!next?.length) return 0;
  const { data: ok } = await db.from("audit_runs").update({ status: "running", started_at: new Date().toISOString() }).eq("id", next[0].id).eq("status", "queued").select("id");
  if (!ok?.length) return 0;
  await researchAudit(db, next[0].id);
  return 1;
}
