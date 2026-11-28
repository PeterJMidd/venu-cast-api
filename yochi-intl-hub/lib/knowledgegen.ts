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
      "ask", { run: null, action: null, visibleMarkets: (markets ?? []).map((m) => m.id), isAdmin: true, marketCode: null, sources }, steps, db);
    if ((body.match(/^## /gm) ?? []).length < 4 || body.length < 2000)
      throw new Error("The research ran out of steps before writing the full page. Try again or narrow the topic.");
    const title = job.topic.split(/[(:]/)[0].trim().replace(/\s+/g, " ").slice(0, 140);
    const links = [...new Map(sources.filter((s) => s.url).map((s) => [s.url, { title: s.title, url: s.url }])).values()].slice(0, 40);
    const prior = (existing ?? []).find((k) => k.title.toLowerCase() === title.toLowerCase());
    let id: string;
    if (prior) {
      await db.from("knowledge").update({ body: `${body}\n\n---\n_Earlier version_\n\n${prior.body}`.slice(0, 200000), sources: links, updated_at: new Date().toISOString(), updated_by: job.created_by }).eq("id", prior.id);
      id = prior.id;
    } else {
      const { data: k } = await db.from("knowledge").insert({ title, category: "playbook", country: job.country, market_id: job.market_id, body, sources: links,
        tags: ["agent-researched"], created_by: job.created_by, updated_by: job.created_by }).select("id").single();
      id = k!.id;
    }
    await db.from("knowledge_jobs").update({ status: "done", knowledge_id: id, finished_at: new Date().toISOString() }).eq("id", jobId);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("knowledge_jobs").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", jobId);
  }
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
