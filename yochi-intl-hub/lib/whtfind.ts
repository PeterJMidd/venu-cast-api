// Look for withholding tax certificates (server only). The research agent
// searches SharePoint and the international email log; a structured extraction
// turns its notes into one suggestion per credit note. Admins accept or dismiss.
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;

const Found = z.object({
  matches: z.array(z.object({
    credit_note: z.string(),
    url: z.string().nullable(),
    title: z.string().nullable(),
    reference: z.string().nullable(),
    confidence: z.enum(["high", "medium", "low"]),
    reason: z.string(),
  })),
  notes: z.string().nullable(),
});

export async function findCertificates(db: Db, searchId: string) {
  try {
    const { data: items } = await db.from("wht_items").select("credit_note,market_id,period,outlet,amount_ccy,currency,txn_date,contact")
      .neq("certificate_status", "received").order("txn_date");
    if (!items?.length) {
      await db.from("wht_searches").update({ status: "done", notes: "Every deduction already has a certificate.", finished_at: new Date().toISOString() }).eq("id", searchId);
      return;
    }
    const { data: markets } = await db.from("markets").select("id,code,name,sharepoint_folder");
    const list = items.map((i) => ({ ...i, market: markets?.find((m) => m.id === i.market_id)?.name, folder: markets?.find((m) => m.id === i.market_id)?.sharepoint_folder }));
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];
    const notes = await agentLoop(`Find the withholding tax certificates (or the partner's proof of filing and payment) for these deductions partners made from Yochi IP royalty invoices.
For Singapore the payer files IRAS Form S45 and pays the tax by the 15th of the second month after payment; evidence is usually an S45 acknowledgement / payment slip, a "withholding tax" PDF or a remittance advice showing the 10% deduction.
Deductions without a certificate on file: ${JSON.stringify(list)}
Search SharePoint (try: "S45", "withholding tax", "WHT certificate", "IRAS", the partner name, the month) and search_emails (same terms). Open a promising document with read_document only when the title does not make clear which month it covers.
Report, per credit note, the best matching file or email with its link and why it matches (month, amount, partner). Say plainly when nothing was found. Do not guess a link.`,
      "ask", { run: null, action: null, visibleMarkets: (markets ?? []).map((m) => m.id), isAdmin: true, marketCode: null, sources }, steps, db, { model: modelFor("research"), job: "research" });

    const client = claude("whtfind");
    const res = await client.beta.messages.parse({
      model: modelFor("whtfind"),
      max_tokens: 6000,
      ...fallbackFor(modelFor("whtfind")),
      output_config: { effort: "low", format: betaZodOutputFormat(Found) },
      messages: [{ role: "user", content: `From these research notes, list a match only for credit notes where a specific file or email was found. Use only links that appear in the notes or sources. Credit notes: ${items.map((i) => i.credit_note).join(", ")}.\n\nNOTES:\n${notes}\n\nSOURCES: ${JSON.stringify(sources.slice(0, 40))}` }],
    });
    const x = res.parsed_output;
    if (!x) throw new Error("Could not read the search results");
    const known = new Set(sources.map((s) => s.url).filter(Boolean));
    let found = 0;
    for (const mt of x.matches) {
      if (!items.some((i) => i.credit_note === mt.credit_note)) continue;
      if (mt.url && !known.has(mt.url) && !/^https:\/\/[\w.-]+\.sharepoint\.com\//i.test(mt.url)) continue; // only real SharePoint / found links
      await db.from("wht_items").update({ suggestion: { ...mt, search_id: searchId, at: new Date().toISOString() } }).eq("credit_note", mt.credit_note);
      found++;
    }
    await db.from("wht_searches").update({ status: "done", found, notes: x.notes ?? notes.slice(0, 2000), finished_at: new Date().toISOString() }).eq("id", searchId);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("wht_searches").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", searchId);
  }
}
