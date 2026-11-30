// Keeps the Hub in step with SharePoint "ALL-SHARES/1.International Confidential" (server only).
//  inventorySources: walks every folder (daily), records each file and notices new and changed
//                    ones (by content tag); superseded / to-delete folders are listed, never reviewed
//  reviewSource:     reads one new or changed file (spreadsheets cell by cell, everything else as
//                    PDF), files it in the Documents register and proposes Hub updates with evidence
//  decideSource:     a person accepts or sets aside each proposed update (from Decisions)
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { recordOutcome } from "./recoutcome";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import ExcelJS from "exceljs";
import JSZip from "jszip";
import { selectAll } from "./pages";
import { rulesFor } from "./learning";
import type { sbAdmin } from "./supabase/server";
import { graphToken } from "./mail";

type Db = ReturnType<typeof sbAdmin>;
const GRAPH = "https://graph.microsoft.com/v1.0";
const SITE = "embraceyochi.sharepoint.com:/sites/YochiTeamSharepoint";
const ROOT = "ALL-SHARES/1.International Confidential";
export const TRACKER = /Signed_Agreements_Tracker_v\d+\.xlsx$/i;
export const SET_ASIDE = /^_to_delete\//i;

// First pass on a document (Haiku, a fraction of a cent): is it about the international business at all?
const Check = z.object({
  international: z.boolean().describe("true if the document could matter to the international business; true when unsure"),
  reason: z.string().describe("one short line: what the document is"),
});
async function quickCheck(path: string, content: { text?: string; pdf?: string }) {
  const ask = `Yo-Chi is an Australian frozen-yoghurt group expanding overseas through joint ventures, master franchises and foreign entities (Singapore, the UK, the USA, South-East Asia, Hong Kong and others). Could the document below matter to that international business - an overseas market, partner, JV or franchise deal, a foreign entity, its agreements, tax, filings, fees, royalties, banking, insurance, audit, KYC or compliance, or a trademark abroad?
Answer false only when it plainly does not: marketing artwork or signage, product or ingredient specification sheets, nutrition sheets, photos, blank templates with nothing deal-specific, or purely domestic Australian documents. If in any doubt, answer true.
FILE: ${path}`;
  const msg = await claude("sourcecheck").beta.messages.parse({
    model: modelFor("sourcecheck"), max_tokens: 2000,
    output_config: { effort: "low", format: betaZodOutputFormat(Check) },
    messages: [{ role: "user", content: content.pdf
      ? [{ type: "document", source: { type: "base64", media_type: "application/pdf", data: content.pdf }, title: path.split("/").pop() }, { type: "text", text: ask }]
      : `${ask}\n\nDOCUMENT (start):\n${(content.text ?? "").slice(0, 30000)}` }],
  });
  return msg.parsed_output ?? null;
}
const NEVER_REVIEW = /(^|\/)(superseded|_to_delete|archive|old versions?)(\/|$)|\(\d+\)\.\w+$| - superseded|before v\d/i;
const READABLE = /\.(pdf|docx?|xlsx?|pptx?|txt|csv|md)$/i;

async function g<T>(path: string, token: string): Promise<T> {
  const r = await fetch(path.startsWith("http") ? path : GRAPH + path, { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
  if (!r.ok) throw new Error(`Graph ${r.status}: ${(await r.text()).slice(0, 200)}`);
  return r.json() as Promise<T>;
}

// most important first: the tracker, the drop folder, signed agreements and filings, then markets
export function priorityFor(path: string) {
  if (TRACKER.test(path) && !NEVER_REVIEW.test(path)) return 0;
  if (/^00\. To file/i.test(path)) return 5;
  if (/signed|executed|filings?|certificate|1 Signed agreements|3 Corporate/i.test(path)) return 10;
  if (/^(1\d|2\d)\. /.test(path)) return 20;          // market folders
  if (/^(01|06|90)\. /.test(path)) return 30;          // group, open deals, pipeline
  return 60;                                           // templates, brand, trademarks, partner pack
}

type Item = { id: string; name: string; size: number; cTag?: string; webUrl: string; lastModifiedDateTime: string;
  lastModifiedBy?: { user?: { displayName?: string } }; folder?: { childCount: number }; file?: unknown };

export async function inventorySources(db: Db, opts: { reviewSince?: string } = {}) {
  const { data: run } = await db.from("source_runs").insert({}).select("id").single();
  try {
    const token = await graphToken();
    const site = await g<{ id: string }>(`/sites/${SITE}`, token);
    const drive = await g<{ id: string }>(`/sites/${site.id}/drive`, token);
    const root = await g<{ id: string }>(`/drives/${drive.id}/root:/${encodeURI(ROOT)}`, token);
    const { data: markets } = await db.from("markets").select("id,sharepoint_folder");
    const folders = (markets ?? []).filter((m) => m.sharepoint_folder).map((m) => ({ id: m.id, f: String(m.sharepoint_folder).toLowerCase() }));
    const marketFor = (path: string) => {
      const p = path.toLowerCase();
      if (p.startsWith("25. gcc")) return (markets ?? []).find((m) => /gcc/i.test(String(m.sharepoint_folder)))?.id ?? null;
      const hits = folders.filter((f) => p === f.f || p.startsWith(`${f.f}/`)).sort((a, b) => b.f.length - a.f.length);
      if (!hits.length) return null;
      const best = hits.filter((h) => h.f.length === hits[0].f.length);
      return best.length === 1 ? best[0].id : null;   // a folder shared by several markets stays unassigned
    };
    // walk the tree
    const files: (Item & { path: string })[] = [];
    const queue: { id: string; path: string }[] = [{ id: root.id, path: "" }];
    while (queue.length) {
      const f = queue.shift()!;
      let url: string | null = `/drives/${drive.id}/items/${f.id}/children?$select=id,name,size,cTag,webUrl,lastModifiedDateTime,lastModifiedBy,folder,file&$top=200`;
      while (url) {
        const j: { value: Item[]; "@odata.nextLink"?: string } = await g(url, token);
        for (const it of j.value) {
          const path = f.path ? `${f.path}/${it.name}` : it.name;
          if (it.folder) queue.push({ id: it.id, path });
          else if (it.file) files.push({ ...it, path });
        }
        url = j["@odata.nextLink"] ?? null;
      }
    }
    const known = await selectAll<{ item_id: string; ctag: string | null; review_status: string; deleted_at: string | null }>((a, b) =>
      db.from("source_files").select("item_id,ctag,review_status,deleted_at").order("item_id").range(a, b));   // 1,800+ files: page past the 1,000-row cap
    const byId = new Map(known.map((k) => [k.item_id, k]));
    const firstRun = !known.length;
    const since = opts.reviewSince ? Date.parse(opts.reviewSince) : 0;
    let added = 0, changed = 0;
    const now = new Date().toISOString();
    const rows = files.map((f) => {
      const k = byId.get(f.id);
      const skip = NEVER_REVIEW.test(f.path) || !READABLE.test(f.name);
      let status = k?.review_status ?? "baseline";
      let changedAt: string | undefined;
      if (!k) {
        added++;
        status = skip ? "skipped" : firstRun ? (Date.parse(f.lastModifiedDateTime) >= since || TRACKER.test(f.path) ? "new" : "baseline") : "new";
      } else if (k.ctag !== (f.cTag ?? null) && !skip) {
        changed++; status = "changed"; changedAt = now;
      }
      return { item_id: f.id, path: f.path, name: f.name, top_folder: f.path.split("/")[0], market_id: marketFor(f.path), size: f.size, ctag: f.cTag ?? null,
        modified_at: f.lastModifiedDateTime, modified_by: f.lastModifiedBy?.user?.displayName ?? null, web_url: f.webUrl, priority: priorityFor(f.path),
        review_status: status, deleted_at: null, ...(changedAt ? { changed_at: changedAt } : {}) };
    });
    for (let i = 0; i < rows.length; i += 300) {
      const { error } = await db.from("source_files").upsert(rows.slice(i, i + 300));
      if (error) throw new Error(error.message);
    }
    // files that have gone (moved or deleted)
    const live = new Set(files.map((f) => f.id));
    const gone = known.filter((k) => !live.has(k.item_id) && !k.deleted_at).map((k) => k.item_id);
    for (let i = 0; i < gone.length; i += 300) await db.from("source_files").update({ deleted_at: now }).in("item_id", gone.slice(i, i + 300));
    await db.from("source_runs").update({ finished_at: new Date().toISOString(), files: files.length, new_files: added, changed, removed: gone.length }).eq("id", run!.id);
    return { files: files.length, added, changed, removed: gone.length, driveId: drive.id };
  } catch (e) {
    await db.from("source_runs").update({ finished_at: new Date().toISOString(), error: (e instanceof Error ? e.message : String(e)).slice(0, 500) }).eq("id", run!.id);
    throw e;
  }
}

// ---------- reading a file ----------
const MAX_BYTES = 25 * 1024 * 1024;
async function workbookText(buf: Buffer) {
  const wb = new ExcelJS.Workbook();
  await wb.xlsx.load(buf as unknown as ArrayBuffer);
  const parts: string[] = [];
  wb.eachSheet((ws) => {
    const lines: string[] = [];
    ws.eachRow({ includeEmpty: false }, (row) => {
      const cells = (row.values as unknown[]).slice(1).map((v) => {
        if (v == null) return "";
        if (v instanceof Date) return v.toISOString().slice(0, 10);
        if (typeof v === "object") { const o = v as { text?: string; result?: unknown; richText?: { text: string }[] };
          return o.richText ? o.richText.map((r) => r.text).join("") : o.text ?? (o.result != null ? String(o.result) : ""); }
        return String(v);
      });
      if (cells.some((c) => c.trim())) lines.push(cells.join(" | ").replace(/\s+/g, " ").trim());
    });
    if (lines.length) parts.push(`=== SHEET: ${ws.name} ===\n${lines.join("\n")}`);
  });
  return parts.join("\n\n").slice(0, 180000);
}

// Word / PowerPoint text straight from the file (used when SharePoint's convert-to-PDF refuses, e.g. 406 on some templates)
export function xmlText(xml: string, para: RegExp) {
  return xml.replace(para, "\n").replace(/<w:tab\/>/g, "\t").replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&apos;/g, "'")
    .replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
}
async function officeText(buf: Buffer, name: string) {
  const zip = await JSZip.loadAsync(buf);
  if (/\.docx$/i.test(name)) {
    const parts = Object.keys(zip.files).filter((f) => /^word\/(document|header\d*|footer\d*|footnotes)\.xml$/.test(f)).sort((a, b) => (a === "word/document.xml" ? -1 : b === "word/document.xml" ? 1 : 0));
    const texts = await Promise.all(parts.map(async (f) => xmlText(await zip.file(f)!.async("string"), /<\/w:p>/g)));
    return texts.filter(Boolean).join("\n\n").slice(0, 180000);
  }
  const slides = Object.keys(zip.files).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f)).sort((a, b) => Number(/\d+/.exec(a)![0]) - Number(/\d+/.exec(b)![0]));
  const texts = await Promise.all(slides.map(async (f, i) => `=== SLIDE ${i + 1} ===\n${xmlText(await zip.file(f)!.async("string"), /<\/a:p>/g)}`));
  return texts.join("\n\n").slice(0, 180000);
}

async function readFile(driveId: string, itemId: string, name: string) {
  const token = await graphToken();
  const isPdf = /\.pdf$/i.test(name), isXlsx = /\.xlsx$/i.test(name), isText = /\.(txt|csv|md)$/i.test(name);
  const isOffice = /\.(docx|pptx)$/i.test(name);
  const r = await fetch(`${GRAPH}/drives/${driveId}/items/${itemId}/content${isPdf || isXlsx || isText ? "" : "?format=pdf"}`, { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
  if (!r.ok && isOffice) {
    // conversion refused: read the Word / PowerPoint file itself
    const raw = await fetch(`${GRAPH}/drives/${driveId}/items/${itemId}/content`, { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
    if (!raw.ok) throw new Error(`Download failed (${raw.status})`);
    const rb = Buffer.from(await raw.arrayBuffer());
    if (rb.length > MAX_BYTES) throw new Error(`Too large to read (${Math.round(rb.length / 1e6)} MB)`);
    return { text: await officeText(rb, name) };
  }
  if (!r.ok) throw new Error(`Download failed (${r.status})`);
  const buf = Buffer.from(await r.arrayBuffer());
  if (buf.length > MAX_BYTES) throw new Error(`Too large to read (${Math.round(buf.length / 1e6)} MB)`);
  if (isXlsx) return { text: await workbookText(buf) };
  if (isText) return { text: buf.toString("utf8").slice(0, 180000) };
  return { pdf: buf.toString("base64") };
}

// ---------- reviewing a file against the Hub ----------
const S = (d: string) => z.string().describe(`${d}; "" if none`);
const Review = z.object({
  summary: z.string().describe("2-4 sentences: what this document is and what matters in it for the international business"),
  relevant: z.boolean().describe("false for marketing artwork, generic templates with nothing deal-specific, duplicates, or anything with no bearing on the Hub"),
  doc_type: z.enum(["agreement", "invoice", "approval", "filing", "certificate", "declaration", "due_diligence", "bank", "board", "corporate", "plan", "correspondence", "other"]),
  version_status: z.enum(["draft", "executed", "final", "superseded"]),
  doc_date: S("date of the document, YYYY-MM-DD"),
  counterparty: S("the other party"),
  updates: z.array(z.object({
    kind: z.enum(["obligation", "action", "issue", "fee_check", "market", "contact", "knowledge"]),
    title: z.string().describe("short and specific"),
    detail: z.string().describe("what the document says, what the Hub has now (if different), and what should change"),
    evidence: S("exact wording, with sheet/clause/page"),
    due: S("YYYY-MM-DD for obligations and actions"),
    frequency: z.enum(["once", "weekly", "monthly", "quarterly", "half_yearly", "annual", "none"]),
    severity: z.enum(["critical", "high", "medium", "low"]),
    field: z.enum(["stage", "partner_name", "structure", "yochi_share", "entities", "summary", "next_milestone", "next_milestone_date", "none"]),
    value: S("the new value for a market field, or the contact's email for a contact"),
  })).describe("only changes the Hub does not already reflect, at most 40, most important first; empty if the Hub is up to date"),
});
export type SourceFinding = z.infer<typeof Review>["updates"][number] & { id: string; decision: string | null };

async function hubContext(db: Db, marketId: string | null, wide: boolean) {
  const mq = wide ? db.from("markets").select("id,code,name,stage,partner_name,structure,yochi_share,entities,summary,next_milestone,next_milestone_date").eq("is_active", true)
    : db.from("markets").select("id,code,name,stage,partner_name,structure,yochi_share,entities,summary,next_milestone,next_milestone_date").eq("id", marketId ?? "00000000-0000-0000-0000-000000000000");
  const scope = <T extends { eq: (c: string, v: string) => T; is: (c: string, v: null) => T }>(q: T) => (wide ? q : marketId ? q.eq("market_id", marketId) : q.is("market_id", null));
  const [{ data: markets }, { data: obs }, { data: fees }, { data: issues }, { data: actions }] = await Promise.all([
    mq,
    scope(db.from("obligations").select("market_id,title,frequency,first_due,owed_by").eq("is_active", true) as never),
    scope(db.from("fee_terms").select("market_id,fee_type,rate_pct,amount,currency,basis,due_rule") as never),
    scope(db.from("issues").select("market_id,title,severity").neq("status", "resolved") as never),
    scope(db.from("actions").select("market_id,title,due_date,status").not("status", "in", "(done,cancelled)").limit(300) as never),
  ]);
  const code = (id: string | null) => (markets ?? []).find((m) => m.id === id)?.code ?? "GROUP";
  const tag = <T extends { market_id: string | null }>(rows: T[] | null) => (rows ?? []).map(({ market_id, ...r }) => ({ market: code(market_id), ...r }));
  return JSON.stringify({ markets, obligations: tag(obs as never), fee_terms: tag(fees as never), open_issues: tag(issues as never), open_actions: tag(actions as never) }).slice(0, 120000);
}

export async function reviewSource(db: Db, itemId: string, driveId: string) {
  const { data: f } = await db.from("source_files").select("*").eq("item_id", itemId).single();
  if (!f) return null;
  await db.from("source_files").update({ review_status: "reviewing", error: null }).eq("item_id", itemId);
  try {
    // files someone has set aside for deletion are not worth reading at all
    if (SET_ASIDE.test(f.path)) {
      await db.from("source_files").update({ review_status: "skipped", reviewed_at: new Date().toISOString(), error: "In a folder set aside for deletion" }).eq("item_id", itemId);
      return { findings: 0, relevant: false };
    }
    const content = await readFile(driveId, itemId, f.name);
    const tracker = TRACKER.test(f.path);
    // a cheap first pass (Haiku): marketing artwork, product sheets, blank templates and domestic files stop here
    // instead of a full review against the whole Hub; anything in doubt goes on to the full review
    if (!tracker) {
      const first = await quickCheck(f.path, content).catch(() => null);   // a failed first pass never blocks the review
      if (first && !first.international) {
        await db.from("source_files").update({ review_status: "skipped", reviewed_at: new Date().toISOString(), error: `First pass: ${first.reason}`.slice(0, 500) }).eq("item_id", itemId);
        return { findings: 0, relevant: false };
      }
    }
    const reviewModel = tracker ? "claude-opus-5-5" : modelFor("sourcesync");
    const wide = tracker || !f.market_id;
    const ctx = await hubContext(db, f.market_id, wide);
    const houseRules = await rulesFor(db, ["documents", "general"], { marketId: f.market_id, allMarkets: wide });
    const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
    const ask = `You keep the Yo-Chi International Hub in step with the international SharePoint folder. Today is ${today}.
FILE: ${f.path} (modified ${String(f.modified_at).slice(0, 10)}${f.modified_by ? ` by ${f.modified_by}` : ""})
${TRACKER.test(f.path) ? "This is the SIGNED AGREEMENTS TRACKER, the team's master record of every deal: compare EVERY sheet (deal summary, per-market tabs, funding & fees, support windows, D&O and insurance, annual business plan deadlines, compliance register, entities, grants) with the Hub and list every difference or missing item.\n" : ""}
${houseRules}WHAT THE HUB HOLDS NOW: ${ctx}

List only what should change in the Hub because of this document: obligations (recurring or one-off deadlines with a date) the Hub lacks or has wrong; actions someone must take; issues (risks, breaches, gaps, money owed); fee_check when the document changes fees, royalties or payment terms (the Hub will re-read the executed agreement); market field updates; external contacts named with an email; knowledge worth keeping. Quote the evidence. Do not repeat what the Hub already has. At most 40 updates, the most important first. Facts only from the document.`;
    // streamed with room to write: the tracker alone can hold dozens of differences
    const msg = await claude("sourcesync").beta.messages.stream({
      model: reviewModel, max_tokens: 32000, ...fallbackFor(reviewModel),
      output_config: { effort: tracker ? "high" : "low", format: betaZodOutputFormat(Review) },
      messages: [{ role: "user", content: content.pdf
        ? [{ type: "document", source: { type: "base64", media_type: "application/pdf", data: content.pdf }, title: f.name }, { type: "text", text: ask }]
        : `${ask}

DOCUMENT CONTENT:
${content.text}` }],
    }).finalMessage();
    if (msg.stop_reason === "max_tokens") throw new Error("The review was too long to finish; it will be retried");
    const raw = msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("");
    const x = Review.parse(JSON.parse(raw));
    if (!x) throw new Error("Could not read the review");
    // file it in the Documents register (one row per file, kept up to date)
    let documentId = f.document_id as string | null;
    if (x.relevant) {
      const doc = { title: f.name, market_id: f.market_id, doc_type: x.doc_type, version_status: x.version_status, kind: "link", url: f.web_url, sharepoint_path: f.path,
        doc_date: /^\d{4}-\d{2}-\d{2}$/.test(x.doc_date) ? x.doc_date : null, counterparty: x.counterparty || null, notes: x.summary.slice(0, 2000) };
      if (documentId) await db.from("documents").update(doc).eq("id", documentId);
      else documentId = ((await db.from("documents").insert(doc).select("id").single()).data as { id: string } | null)?.id ?? null;
    }
    const tidy = (t: string) => t.replace(/<br\s*\/?>/gi, "\n").replace(/<\/?(p|div|ul|li)>/gi, "\n").replace(/\n{3,}/g, "\n\n").trim();
    const findings: SourceFinding[] = (x.relevant ? x.updates : []).map((u) => ({ ...u, detail: tidy(u.detail), evidence: tidy(u.evidence), id: crypto.randomUUID(), decision: null }));
    const { data: rv } = await db.from("source_reviews").insert({ item_id: itemId, market_id: f.market_id, file_name: f.name, web_url: f.web_url, summary: x.summary, findings }).select("id").single();
    await db.from("source_files").update({ review_status: x.relevant ? "reviewed" : "skipped", reviewed_at: new Date().toISOString(), review_id: rv?.id ?? null, document_id: documentId }).eq("item_id", itemId);
    return { findings: findings.length, relevant: x.relevant };
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);
    await db.from("source_files").update({ review_status: /^Too large to read/.test(msg) ? "skipped" : "failed", error: msg.slice(0, 500) }).eq("item_id", itemId);
    return null;
  }
}

// a few files at a time (the agents cron calls this every 5 minutes)
export async function processSourceQueue(db: Db, n = 3) {
  const { data: next } = await db.from("source_files").select("item_id").in("review_status", ["new", "changed"]).is("deleted_at", null)
    .order("priority").order("modified_at", { ascending: false }).limit(n);
  if (!next?.length) return 0;
  const token = await graphToken();
  const site = await g<{ id: string }>(`/sites/${SITE}`, token);
  const drive = await g<{ id: string }>(`/sites/${site.id}/drive`, token);
  const claimed: string[] = [];
  for (const r of next) {
    const { data: ok } = await db.from("source_files").update({ review_status: "queued", reviewed_at: new Date().toISOString() }).eq("item_id", r.item_id).in("review_status", ["new", "changed"]).select("item_id");
    if (ok?.length) claimed.push(r.item_id);
  }
  await Promise.all(claimed.map((id) => reviewSource(db, id, drive.id)));
  return claimed.length;
}

// ---------- applying a decision ----------
export async function decideSource(db: Db, reviewId: string, findingId: string, decision: "accept" | "keep", me: { id: string; name: string }) {
  const { data: rv } = await db.from("source_reviews").select("*").eq("id", reviewId).single();
  if (!rv) throw new Error("Review not found");
  const findings = rv.findings as SourceFinding[];
  const f = findings.find((x) => x.id === findingId);
  if (!f) throw new Error("Finding not found");
  if (f.decision) throw new Error("Already decided");
  const src = `From ${rv.file_name}${rv.web_url ? ` (${rv.web_url})` : ""}`;
  const due = /^\d{4}-\d{2}-\d{2}$/.test(f.due) ? f.due : null;
  let result = "set aside";
  let feeRunId: string | null = null;
  if (decision === "accept") {
    switch (f.kind) {
      case "obligation": {
        if (!due) throw new Error("This obligation has no date - add it from the Registers page instead");
        await db.from("obligations").insert({ market_id: rv.market_id, stream: "statutory", title: f.title.slice(0, 200), description: `${f.detail}\n\n${src}`,
          frequency: f.frequency === "none" ? "once" : f.frequency, first_due: due, needs_verification: true, source_quote: f.evidence || null });
        await db.rpc("generate_events", { p_months: 15 });
        result = "obligation added"; break;
      }
      case "action": {
        await db.from("actions").insert({ title: f.title.slice(0, 200), description: `${f.detail}\n\n${f.evidence ? `"${f.evidence}"\n\n` : ""}${src}`, market_id: rv.market_id,
          due_date: due, priority: f.severity === "critical" ? "urgent" : f.severity === "high" ? "high" : "normal", source: "system", created_by: me.id, sync_dirty: true });
        result = "task created"; break;
      }
      case "issue": {
        await db.from("issues").upsert({ source_ref: `src:${reviewId}:${findingId}`, market_id: rv.market_id, title: f.title.slice(0, 300),
          description: `${f.detail}\n\n${f.evidence ? `"${f.evidence}"\n\n` : ""}${src}`, severity: f.severity === "low" ? "low" : f.severity, raised_by: `Document review (accepted by ${me.name})` }, { onConflict: "source_ref" });
        result = "issue raised"; break;
      }
      case "fee_check": {
        if (!rv.market_id) throw new Error("No market for this document");
        const { data: run } = await db.from("fee_verifications").insert({ market_id: rv.market_id, created_by: me.id, status: "running" }).select("id").single();
        feeRunId = run?.id ?? null;
        result = "fee check started"; break;
      }
      case "market": {
        if (!rv.market_id || f.field === "none") throw new Error("No market field to update");
        const v = f.field === "yochi_share" ? Number(String(f.value).replace(/[^\d.]/g, "")) : f.field === "next_milestone_date" ? (/^\d{4}-\d{2}-\d{2}$/.test(f.value) ? f.value : null) : f.value;
        await db.from("markets").update({ [f.field]: v }).eq("id", rv.market_id);
        result = `${f.field.replace(/_/g, " ")} updated`; break;
      }
      case "contact": {
        const email = /@/.test(f.value) ? f.value.toLowerCase() : null;
        const { data: c } = await db.from("contacts").insert({ full_name: f.title.slice(0, 120), email, notes: `${f.detail}\n\n${src}`, approved: true }).select("id").single();
        if (c && rv.market_id) await db.from("contact_markets").insert({ contact_id: c.id, market_id: rv.market_id });
        result = "contact added"; break;
      }
      case "knowledge": {
        const { data: m } = rv.market_id ? await db.from("markets").select("name").eq("id", rv.market_id).single() : { data: { name: "Group" } };
        const title = `${m?.name ?? "Group"}: notes from documents`;
        const section = `## ${f.title}\n${f.detail}${f.evidence ? `\n\n> ${f.evidence}` : ""}\n\n_${src}_`;
        const { data: k } = await db.from("knowledge").select("id,body").eq("title", title).maybeSingle();
        if (k) await db.from("knowledge").update({ body: `${k.body}\n\n${section}`, updated_by: me.id }).eq("id", k.id);
        else await db.from("knowledge").insert({ title, category: "reference", market_id: rv.market_id, body: section, tags: ["from-documents"], created_by: me.id, updated_by: me.id });
        result = "added to knowledge"; break;
      }
    }
  }
  await recordOutcome(db, { source: "document", item_ref: `${reviewId}:${findingId}`, market_id: rv.market_id, title: f.title, rec: (f as { rec?: { action?: string } }).rec, decision, who: me.name });
  f.decision = `${decision} (${result}) by ${me.name} at ${new Date().toISOString()}`;
  await db.from("source_reviews").update({ findings }).eq("id", reviewId);
  return { result, feeRunId };
}
