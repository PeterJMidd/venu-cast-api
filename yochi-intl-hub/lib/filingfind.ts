// Look for copies of filings (server only). For deadlines that are past due, or
// marked filed with no copy, the research agent searches SharePoint (and the
// international email log) and a structured extraction proposes one document
// per deadline. Only links the agent actually found are kept.
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;
const BATCH = 8;  // the agent has a step limit: a few deadlines per search

const Found = z.object({
  matches: z.array(z.object({
    event_id: z.string(),
    url: z.string(),
    title: z.string().nullable(),
    reference: z.string().nullable(),
    filed_on: z.string().nullable().describe("YYYY-MM-DD if the document shows when it was lodged"),
    confidence: z.enum(["high", "medium", "low"]),
    reason: z.string(),
  })),
  notes: z.string().nullable(),
});

export async function findFilings(db: Db, searchId: string) {
  try {
    const today = new Date().toISOString().slice(0, 10);
    const { data: evs } = await db.from("events")
      .select("id,title,starts_on,status,market_id,document_id,obligations!inner(entity,authority,evidence,needs_copy)")
      .eq("kind", "deadline").eq("obligations.needs_copy", true).is("document_id", null).is("suggestion", null)
      .or(`status.eq.filed,and(status.in.(open,in_progress),starts_on.lt.${today})`).order("starts_on").limit(BATCH);
    if (!evs?.length) {
      await db.from("compliance_searches").update({ status: "done", notes: "Nothing to look for: every past or filed deadline already has a copy or a suggestion.", finished_at: new Date().toISOString() }).eq("id", searchId);
      return;
    }
    const { data: markets } = await db.from("markets").select("id,code,name,sharepoint_folder");
    const list = evs.map((e) => {
      const o = e.obligations as unknown as { entity: string | null; authority: string | null; evidence: string | null };
      const m = markets?.find((x) => x.id === e.market_id);
      return { event_id: e.id, filing: e.title, due: e.starts_on, market: m?.name ?? "Group", folder: m?.sharepoint_folder, entity: o.entity, authority: o.authority, copy_to_find: o.evidence };
    });
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const notes = await agentLoop(`Find the filed copy (lodgement receipt, acknowledgement, submitted return, payment confirmation) for each of these compliance deadlines.
${JSON.stringify(list)}
Search SharePoint with the filing name, the authority, the entity and the period (e.g. "S45 July 2026", "VAT return Q3 2026 I Love Yochi", "Sunbiz annual report"). Prefer files in the market's folder or a Tax / Compliance / Filings folder. Open a document with read_document only when the title does not show which period it covers.
Report, per event_id, the best matching file with its SharePoint link, the reference and lodgement date if shown, and why it matches. Say plainly when nothing was found. Never guess a link.`,
      "ask", { run: null, action: null, visibleMarkets: (markets ?? []).map((m) => m.id), isAdmin: true, marketCode: null, sources }, steps, db, { model: modelFor("research"), job: "research" });

    if (!notes.trim()) throw new Error("The search ran out of steps before reporting. Run it again.");
    const client = claude("filingfind");
    const res = await client.beta.messages.parse({
      model: modelFor("filingfind"),
      max_tokens: 8000,
      ...fallbackFor(modelFor("filingfind")),
      output_config: { effort: "low", format: betaZodOutputFormat(Found) },
      messages: [{ role: "user", content: `From these research notes, list a match only where a specific document was found for that deadline. Use only links that appear in the sources. Valid event_ids: ${evs.map((e) => e.id).join(", ")}.\n\nNOTES:\n${notes}\n\nSOURCES: ${JSON.stringify(sources.slice(0, 60))}` }],
    });
    const x = res.parsed_output;
    if (!x) throw new Error("Could not read the search results");
    const known = new Set(sources.map((s) => s.url).filter(Boolean));
    let found = 0;
    for (const mt of x.matches) {
      if (!evs.some((e) => e.id === mt.event_id) || !known.has(mt.url)) continue;
      const filed = mt.filed_on && /^\d{4}-\d{2}-\d{2}$/.test(mt.filed_on) ? mt.filed_on : null;
      await db.from("events").update({ suggestion: { ...mt, filed_on: filed, search_id: searchId, at: new Date().toISOString() } }).eq("id", mt.event_id);
      found++;
    }
    await db.from("compliance_searches").update({ status: "done", checked: evs.length, found, notes: (x.notes ?? notes).slice(0, 3000), finished_at: new Date().toISOString() }).eq("id", searchId);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("compliance_searches").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", searchId);
  }
}
