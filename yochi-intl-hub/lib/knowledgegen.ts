// Playbook writer (server only). The research agent researches a topic from
// official sources (web), Yo-Chi's own documents (SharePoint), the data lake
// and the Hub (actions, contacts, filings), then writes a practical playbook.
// An existing page with the same title is extended, not duplicated.
import Anthropic from "@anthropic-ai/sdk";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;

export const SUGGESTED: { topic: string; country: string }[] = [
  { topic: "Opening a US bank account for a new LLC (EIN, KYC, beneficial ownership, who signs, timelines)", country: "USA" },
  { topic: "US sales tax: when you must register, how to register and how to file and pay, state by state for Texas, Florida, New York and California", country: "USA" },
  { topic: "US payroll set-up by state (Texas, Florida, New York, California): state withholding, unemployment insurance, workers' compensation, new-hire reporting, quarterly 941 / state returns", country: "USA" },
  { topic: "Changing the responsible party on a US EIN (Form 8822-B): who can be named, what to file, where, and how long it takes", country: "USA" },
  { topic: "Annual compliance for a foreign-owned US LLC: Form 5472 / pro forma 1120, Delaware franchise tax, state annual reports (Texas, Florida, New York, California), registered agents", country: "USA" },
  { topic: "US withholding on royalties paid to Yochi IP (Australia): W-8BEN-E, treaty rate, Forms 1042 / 1042-S, and claiming the credit in Australia", country: "USA" },
  { topic: "Franchising in the US: FDD, franchise registration states (New York, California), audited financials and renewals", country: "USA" },
  { topic: "Singapore withholding tax on royalties (S45): who files, rates, deadlines, penalties, and the certificate Yochi IP needs", country: "Singapore" },
  { topic: "UK withholding on royalties (CT61) and the UK JV's VAT and Companies House obligations", country: "United Kingdom" },
  { topic: "Entering the UAE / GCC: franchise registration, document attestation and legalisation, and choosing a partner structure", country: "GCC / Middle East" },
];

export async function writePlaybook(db: Db, jobId: string) {
  const { data: job } = await db.from("knowledge_jobs").select("*").eq("id", jobId).single();
  if (!job) return;
  if (job.kind === "refresh") return refreshPlaybook(db, job);
  await db.from("knowledge_jobs").update({ status: "running", started_at: new Date().toISOString(), attempts: (job.attempts ?? 0) + 1 }).eq("id", jobId);
  try {
    const { data: markets } = await db.from("markets").select("id,code,name");
    const { data: existing } = await db.from("knowledge").select("id,title,body").limit(200);
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const body = await agentLoop(`Write a practical playbook for Yo-Chi's international team on: ${job.topic}${job.country ? ` (country: ${job.country})` : ""}.
Who reads it: Yo-Chi finance staff (Australia) who need to get this done, often with an outside adviser.
Research: use web_search for the official rules (government and tax authority sites first: IRS, state revenue departments, IRAS, HMRC, ATO, etc.), search_hub for our own actions, contacts (advisers who handle this), filings and past lessons, and search_sharepoint for our documents. Quote numbers (rates, thresholds, fees, deadlines) with their source; say "check with the adviser" where rules vary or are uncertain.
Existing knowledge pages (do not repeat them; link by title where relevant): ${(existing ?? []).map((k) => k.title).join("; ")}
Write the page in markdown with exactly these sections:
## In one minute (5 bullets: what it is, when it applies to us, who does it, cost, how long)
## Step by step (numbered; each step: what, where/which form or portal, who, documents needed, typical time)
## State by state / variations (a table where the rules differ by state or entity type)
## Deadlines and ongoing obligations (a table: obligation, frequency, due date, authority, evidence to keep)
## Yo-Chi specifics (our entities, what we've already done, open items, our adviser and contact for this)
## Traps and lessons
## Official sources (links)
Facts only from your research; mark anything you could not confirm.`,
      "ask", { run: null, action: null, visibleMarkets: (markets ?? []).map((m) => m.id), isAdmin: true, marketCode: null, sources }, steps, db, { maxTokens: 32000 });
    if ((body.match(/^## /gm) ?? []).length < 4 || body.length < 2000)
      throw new Error("The research ran out of steps before writing the full page. Try again or narrow the topic.");
    const title = job.topic.split(/[(:]/)[0].trim().replace(/\s+/g, " ").slice(0, 140);
    const links = [...new Map(sources.filter((s) => s.url).map((s) => [s.url, { title: s.title, url: s.url }])).values()].slice(0, 40);
    const prior = (existing ?? []).find((k) => k.title.toLowerCase() === title.toLowerCase());
    let id: string;
    if (prior) {
      // the database keeps the old text in knowledge_versions
      await db.from("knowledge").update({ body, sources: links, updated_by: job.created_by, reviewed_at: new Date().toISOString(), review_every_days: 90 }).eq("id", prior.id);
      id = prior.id;
    } else {
      const { data: k } = await db.from("knowledge").insert({ title, category: "playbook", country: job.country, market_id: job.market_id, body, sources: links,
        tags: ["agent-researched"], created_by: job.created_by, updated_by: job.created_by, reviewed_at: new Date().toISOString(), review_every_days: 90 }).select("id").single();
      id = k!.id;
    }
    await db.from("knowledge_jobs").update({ status: "done", knowledge_id: id, finished_at: new Date().toISOString() }).eq("id", jobId);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("knowledge_jobs").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", jobId);
  }
}

// "## What changed (date)" section at the end of a re-checked page
export const CHANGED = /^## What changed[^\n]*\n([\s\S]*?)(?=^## |(?![\s\S]))/m;

// Re-check an existing playbook against current official sources and the Hub.
// Keeps the structure and every Yo-Chi lesson; the old text goes to the version history.
async function refreshPlaybook(db: Db, job: { id: string; knowledge_id: string | null; attempts: number | null; created_by: string | null }) {
  await db.from("knowledge_jobs").update({ status: "running", started_at: new Date().toISOString(), attempts: (job.attempts ?? 0) + 1 }).eq("id", job.id);
  try {
    const { data: page } = await db.from("knowledge").select("*").eq("id", job.knowledge_id!).single();
    if (!page) throw new Error("The page no longer exists");
    const { data: markets } = await db.from("markets").select("id");
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
    const since = String(page.reviewed_at ?? page.updated_at).slice(0, 10);
    const out = await agentLoop(`Re-check this playbook for Yo-Chi's international team. It was last checked on ${since}; today is ${today}.
1. Use web_search on the official sources (tax authorities, state revenue departments, company registries) to confirm every rate, threshold, fee, form number, portal and deadline in the page. Look specifically for rule changes since ${since}.
2. Use search_hub for what Yo-Chi has done since then (completed actions, filings, contacts, lessons) and bring "Yo-Chi specifics" up to date.
3. Return the COMPLETE updated page in markdown: the same sections in the same order; keep every lesson and team note already in the page (only correct one if a source proves it wrong); fix anything out of date; quote the source for every number.
4. End with a section "## What changed (${today})": one bullet per change with its source, or the single bullet "No changes found - every figure re-confirmed." if nothing changed.

THE PAGE: ${page.title}

${page.body}`,
      "ask", { run: null, action: null, visibleMarkets: (markets ?? []).map((m) => m.id), isAdmin: true, marketCode: null, sources }, steps, db, { maxTokens: 32000 });
    if ((out.match(/^## /gm) ?? []).length < 4 || out.length < Math.min(2000, page.body.length * 0.6) || !CHANGED.test(out))
      throw new Error("The re-check ran out of steps before returning the full page; the playbook was left as it was.");
    const note = (out.match(CHANGED)?.[1] ?? "").trim().slice(0, 4000);
    const unchanged = /no changes found/i.test(note) && note.split("\n").filter((l) => l.trim()).length <= 1;
    const links = [...new Map([...((page.sources ?? []) as { title: string; url?: string }[]), ...sources.filter((s) => s.url).map((s) => ({ title: s.title, url: s.url }))]
      .map((s) => [s.url, s])).values()].slice(0, 50);
    const now = new Date().toISOString();
    // nothing changed: just record the check; otherwise replace the text (the old text is versioned by the database)
    await db.from("knowledge").update(unchanged
      ? { reviewed_at: now, last_change_note: note }
      : { body: out.replace(CHANGED, "").trim(), sources: links, reviewed_at: now, last_change_note: note, updated_by: job.created_by }).eq("id", page.id);
    await db.from("knowledge_jobs").update({ status: "done", finished_at: now }).eq("id", job.id);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("knowledge_jobs").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", job.id);
  }
}

// Queue re-checks for pages past their review date (oldest first), a few a day.
// ids: re-check these pages now, whatever their date ("Re-check now").
export async function queueRefreshes(db: Db, opts: { max?: number; ids?: string[]; createdBy?: string | null } = {}) {
  let q = db.from("knowledge").select("id,title,reviewed_at,review_every_days,updated_at,country,market_id");
  q = opts.ids ? q.in("id", opts.ids) : q.not("review_every_days", "is", null);
  const { data: pages } = await q.limit(500);
  const due = opts.ids ? (pages ?? [])
    : (pages ?? []).filter((p) => Date.parse(p.reviewed_at ?? p.updated_at) + p.review_every_days * 86400_000 < Date.now())
      .sort((a, b) => String(a.reviewed_at ?? a.updated_at).localeCompare(String(b.reviewed_at ?? b.updated_at)));
  if (!due.length) return 0;
  const { data: open } = await db.from("knowledge_jobs").select("knowledge_id").eq("kind", "refresh").in("status", ["queued", "running"]);
  const busy = new Set((open ?? []).map((o) => o.knowledge_id));
  const pick = due.filter((p) => !busy.has(p.id)).slice(0, opts.max ?? 1);
  if (pick.length) await db.from("knowledge_jobs").insert(pick.map((p) => ({ kind: "refresh", topic: `Re-check: ${p.title}`, knowledge_id: p.id,
    country: p.country, market_id: p.market_id, status: "queued", created_by: opts.createdBy ?? null })));
  return pick.length;
}

// work through queued playbooks two at a time
export async function processKnowledgeQueue(db: Db, n = 2) {
  const { data: next } = await db.from("knowledge_jobs").select("id").eq("status", "queued").order("created_at").limit(n);
  const claimed: string[] = [];
  for (const j of next ?? []) {   // claim first, so two workers never write the same playbook
    const { data: ok } = await db.from("knowledge_jobs").update({ status: "running", started_at: new Date().toISOString() }).eq("id", j.id).eq("status", "queued").select("id");
    if (ok?.length) claimed.push(j.id);
  }
  await Promise.all(claimed.map((id) => writePlaybook(db, id)));
  return claimed.length;
}
