// Done detection (server only). Tasks with new evidence since the Hub last looked (updates from email,
// Asana or people; emails linked; documents linked) are judged: is the task now complete?
//  - done, high confidence, not tied to a compliance deadline -> closed by the Hub, evidence posted as an
//    update (also to Asana), one click to reopen
//  - done with medium confidence, or tied to a compliance deadline (needs filing date, reference, copy)
//    -> "Tasks that look done" in Decisions
//  - partly done -> the remaining step is noted on the task, nothing closed
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";
import { selectAll } from "./pages";
import { pushComment } from "./asanacomments";
import { recordWait } from "./waits";

type Db = ReturnType<typeof sbAdmin>;
export const HUB_AUTHOR = "Hub (done check)";
const BATCH = 8;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };

const Verdicts = z.object({
  results: z.array(z.object({
    action_id: z.string(),
    verdict: z.enum(["done", "partly", "not_done"]),
    confidence: z.enum(["high", "medium", "low"]).describe("high only when the evidence states plainly that THIS task's outcome happened (lodged, paid, signed, received, sent, confirmed) for this occurrence/period"),
    evidence: z.string().describe("the words that show it, with who and when; \"\" for not_done"),
    evidence_url: z.string().describe("link of the email or document holding the evidence, or \"\""),
    evidence_date: z.string().describe("YYYY-MM-DD the thing happened, or \"\""),
    remaining: z.string().describe("for partly: the step still left and who owns it; otherwise \"\""),
    waiting_on: z.enum(["external", "internal", "none"]).describe("if the task is not done: is the next step blocked on someone answering or acting? external = adviser, partner, bank, authority, landlord; internal = someone at Yo-Chi (e.g. a signature or approval); none = the owner can just do it"),
    waiting_on_name: z.string().describe("person (and firm) we are waiting on, or \"\""),
    waiting_on_email: z.string().describe("their email address if it appears in the evidence, else \"\""),
    waiting_for: z.string().describe("what exactly we are waiting for, or \"\""),
    waiting_since: z.string().describe("YYYY-MM-DD we asked / handed it to them, or \"\""),
  })),
});

// Which open tasks have something new since the last check (pure, for tests)
export function needsCheck(a: { done_checked_at: string | null; created_at: string }, latestEvidence: string | null) {
  if (!latestEvidence) return false;
  return latestEvidence > (a.done_checked_at ?? "");
}

// Auto-close only on clear evidence, never for compliance deadlines (they need filing details and a copy)
export function routeVerdict(v: { verdict: string; confidence: string }, deadlineLinked: boolean): "auto_close" | "decision" | "note" | "none" {
  if (v.verdict === "done" && v.confidence === "high" && !deadlineLinked) return "auto_close";
  if (v.verdict === "done" && (v.confidence === "high" || v.confidence === "medium")) return "decision";
  if (v.verdict === "partly" && v.confidence !== "low") return "note";
  return "none";
}

export async function detectDone(db: Db, opts: { limit?: number; actionIds?: string[]; dry?: boolean; force?: boolean } = {}) {
  const stats = { looked: 0, closed: 0, to_decide: 0, partly: 0, errors: 0, preview: [] as { task: string; route: string; verdict: string; confidence: string; evidence: string; waiting: string }[] };
  const lookback = new Date(Date.now() - 30 * 86400_000).toISOString();
  const open = await selectAll((a, b) => {
    let q = db.from("actions").select("id,title,description,due_date,created_at,done_checked_at,market_id,stream,status,assignee_text,profiles:assignee_id(full_name),markets(code,name)")
      .not("status", "in", "(done,cancelled)");
    if (opts.actionIds?.length) q = q.in("id", opts.actionIds);
    return q.order("id").range(a, b);
  });
  if (!open?.length) return stats;
  const ids = open.map((a) => a.id);
  // latest evidence per task (in chunks: long .in() lists overflow the request)
  const latest = new Map<string, string>();
  const bump = (id: string, at: string) => { if (at > (latest.get(id) ?? "")) latest.set(id, at); };
  for (let i = 0; i < ids.length; i += 150) {
    const chunk = ids.slice(i, i + 150);
    const [cm, em, { data: dl }] = await Promise.all([   // comments + emails on 150 tasks can pass the 1,000-row cap: page them
      selectAll((a, b) => db.from("comments").select("action_id,created_at,author_text").in("action_id", chunk).gte("created_at", lookback).order("id").range(a, b)),
      selectAll((a, b) => db.from("email_items").select("action_id,created_at").in("action_id", chunk).gte("created_at", lookback).order("id").range(a, b)),
      db.from("document_links").select("action_id,documents(created_at)").in("action_id", chunk),
    ]);
    for (const c of cm) if (c.author_text !== HUB_AUTHOR) bump(c.action_id, c.created_at);   // (.neq would also drop people's comments: author_text is null)
    for (const e of em) if (e.action_id) bump(e.action_id, e.created_at);
    for (const d of (dl ?? []) as unknown as { action_id: string; documents: { created_at: string } | null }[]) if (d.documents && d.documents.created_at >= lookback) bump(d.action_id, d.documents.created_at);
  }
  const todo = open.filter((a) => (opts.force ? latest.has(a.id) : needsCheck(a, latest.get(a.id) ?? null)))
    .sort((a, b) => (latest.get(b.id) ?? "").localeCompare(latest.get(a.id) ?? "")).slice(0, opts.limit ?? 24);
  if (!todo.length) return stats;

  const { data: deadlines } = await db.from("events").select("action_id").in("action_id", todo.map((a) => a.id));
  const deadlineLinked = new Set((deadlines ?? []).map((e) => e.action_id));
  const rules = await rulesFor(db, ["plans", "general"], { allMarkets: true });
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const client = new Anthropic();

  for (let i = 0; i < todo.length; i += BATCH) {
    const batch = todo.slice(i, i + BATCH);
    const blocks = [];
    for (const a of batch) {
      const [{ data: cm }, { data: em }, { data: docs }] = await Promise.all([
        db.from("comments").select("body,author_text,created_at").eq("action_id", a.id).order("created_at", { ascending: false }).limit(12),
        db.from("email_items").select("from_address,subject,received_at,summary,snippet,web_link").eq("action_id", a.id).order("received_at", { ascending: false }).limit(8),
        db.from("document_links").select("documents(title,doc_type,version_status,doc_date,url,notes)").eq("action_id", a.id).limit(10),
      ]);
      const m = a.markets as unknown as { code: string; name: string } | null;
      const owner = (a.profiles as unknown as { full_name: string | null } | null)?.full_name ?? a.assignee_text ?? "unassigned";
      blocks.push(`=== TASK ${a.id}
Title: ${a.title}
Detail: ${cut(a.description, 800) || "(none)"}
Market: ${m ? `${m.name} (${m.code})` : "Group"} | stream ${a.stream ?? "-"} | owner ${owner} | due ${a.due_date ?? "none"} | created ${a.created_at.slice(0, 10)}${deadlineLinked.has(a.id) ? " | TIED TO A COMPLIANCE DEADLINE" : ""}
UPDATES (newest first): ${JSON.stringify((cm ?? []).map((c) => ({ when: c.created_at.slice(0, 10), by: c.author_text ?? "team", text: cut(c.body, 700) })))}
EMAILS: ${JSON.stringify((em ?? []).map((e) => ({ when: String(e.received_at ?? "").slice(0, 10), from: e.from_address, subject: e.subject, summary: e.summary, snippet: cut(e.snippet, 400), link: e.web_link })))}
DOCUMENTS: ${JSON.stringify(((docs ?? []) as unknown as { documents: Record<string, unknown> | null }[]).map((d) => d.documents).filter(Boolean).map((d) => ({ ...d, notes: cut(d!.notes, 300) })))}`);
    }
    try {
      const msg = await client.beta.messages.stream({
        model: "claude-opus-5-5", max_tokens: 8000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
        output_config: { effort: "medium", format: betaZodOutputFormat(Verdicts) },
        messages: [{ role: "user", content: `${rules}You check whether tasks in the Yo-Chi International Hub are now complete, from the evidence attached to each. Today is ${today}.
A task is DONE only when the evidence shows its outcome actually happened - filed/lodged, paid/received, signed/executed, sent, confirmed in writing - for THIS task's occurrence or period (check dates against the task's due date and creation date; an older filing for an earlier period does not complete a new one). A promise, a plan, a draft, "will do", a request, or an unanswered question is NOT done. "Partly" = a real step happened but something specific is still left. When unsure, say not_done.
Use high confidence only for an explicit statement from someone who would know (the adviser, the authority's acknowledgement, the bank/payment record, the signed document, the owner saying it's done).
Also say what each unfinished task is waiting on, if anyone: the party whose reply or action the next step depends on (use the email address from the evidence when you can).
Return one result per task.

${blocks.join("\n\n")}` }],
      }).finalMessage();
      if (msg.stop_reason === "refusal") throw new Error("model declined");
      const x = Verdicts.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
      for (const a of batch) {
        stats.looked++;
        const v = x.results.find((r) => r.action_id === a.id);
        const route = v ? routeVerdict(v, deadlineLinked.has(a.id)) : "none";
        if (opts.dry) { if (v) stats.preview.push({ task: a.title, route, verdict: v.verdict, confidence: v.confidence, evidence: v.evidence || v.remaining, waiting: v.waiting_on === "none" ? "" : `${v.waiting_on}: ${v.waiting_on_name} <${v.waiting_on_email}> for ${v.waiting_for} since ${v.waiting_since}` }); continue; }
        await db.from("actions").update({ done_checked_at: new Date().toISOString() }).eq("id", a.id);
        if (!v) continue;
        // what the task is blocked on (cleared when done or no longer waiting)
        await recordWait(db, a, v.verdict !== "done" && v.waiting_on !== "none" && v.waiting_on_name && v.waiting_for
          ? { type: v.waiting_on as "external" | "internal", name: v.waiting_on_name, email: v.waiting_on_email, waiting_for: v.waiting_for, since: v.waiting_since } : null).catch((e) => console.error("[waits]", e));
        if (route === "none") continue;
        const row = { action_id: a.id, verdict: v.verdict === "done" ? "done" : "partly", confidence: v.confidence === "high" ? "high" : "medium", evidence: cut(v.evidence, 2000),
          evidence_url: v.evidence_url || null, evidence_date: /^\d{4}-\d{2}-\d{2}$/.test(v.evidence_date) ? v.evidence_date : null, remaining: v.remaining || null };
        // one open check per task: don't stack duplicates
        const { data: openCheck } = await db.from("completion_checks").select("id").eq("action_id", a.id).eq("status", "pending").maybeSingle();
        if (route === "auto_close") {
          await db.from("actions").update({ status: "done", completed_at: row.evidence_date ? `${row.evidence_date}T12:00:00Z` : new Date().toISOString(), sync_dirty: true }).eq("id", a.id);
          await db.from("completion_checks").insert({ ...row, status: "auto_closed", decided_at: new Date().toISOString() });
          if (openCheck) await db.from("completion_checks").update({ status: "accepted", decided_at: new Date().toISOString() }).eq("id", openCheck.id);
          const { data: c } = await db.from("comments").insert({ action_id: a.id, author_text: HUB_AUTHOR,
            body: `Marked done by the Hub: ${row.evidence}${row.evidence_url ? ` (${row.evidence_url})` : ""}. Reopen the task if this isn't right.` }).select("id").single();
          if (c) await pushComment(db, c.id).catch(() => null);
          stats.closed++;
        } else if (route === "decision") {
          if (openCheck) await db.from("completion_checks").update(row).eq("id", openCheck.id);
          else await db.from("completion_checks").insert(row);
          stats.to_decide++;
        } else {
          // partly: note the remaining step once (not on every check)
          const { data: prev } = await db.from("completion_checks").select("remaining").eq("action_id", a.id).eq("verdict", "partly").order("created_at", { ascending: false }).limit(1).maybeSingle();
          if (prev?.remaining === row.remaining) continue;
          await db.from("completion_checks").insert({ ...row, status: "kept", decided_at: new Date().toISOString() });
          await db.from("comments").insert({ action_id: a.id, author_text: HUB_AUTHOR, body: `Progress seen: ${row.evidence}. Still to do: ${row.remaining ?? "see above"}.` });
          stats.partly++;
        }
      }
    } catch (e) {
      console.error("[done-detect]", e instanceof Error ? e.message : e);
      stats.errors += batch.length;
    }
  }
  return stats;
}

// A person's decision on a "looks done" check, or reopening a task the Hub closed.
export async function decideCompletion(db: Db, checkId: string, decision: "accept" | "keep" | "reopen", me: { id: string; name: string }) {
  const { data: c } = await db.from("completion_checks").select("*").eq("id", checkId).single();
  if (!c) throw new Error("Not found");
  const now = new Date().toISOString();
  // a task the Hub closed itself: "accept" confirms it, "keep" (keep it open) reopens it
  if (c.status === "auto_closed" && decision !== "reopen") {
    if (decision === "keep") decision = "reopen";
    else { await db.from("completion_checks").update({ status: "accepted", decided_by: me.id, decided_at: now }).eq("id", checkId); return "Confirmed done"; }
  }
  if (decision === "accept") {
    if (c.status !== "pending") throw new Error("Already decided");
    await db.from("actions").update({ status: "done", completed_at: c.evidence_date ? `${c.evidence_date}T12:00:00Z` : now, sync_dirty: true }).eq("id", c.action_id);
    // the deadline (if any) is marked filed by the actions -> events trigger; keep the evidence as the filing note
    await db.from("events").update({ reference: cut(c.evidence, 300) }).eq("action_id", c.action_id).is("reference", null);
    await db.from("completion_checks").update({ status: "accepted", decided_by: me.id, decided_at: now }).eq("id", checkId);
    await db.from("comments").insert({ action_id: c.action_id, author_id: me.id, body: `Done - confirmed by ${me.name} from the Hub's evidence: ${c.evidence}` });
    return "Marked done";
  }
  if (decision === "reopen") {
    if (c.status !== "auto_closed") throw new Error("Only a task the Hub closed can be reopened here");
    await db.from("actions").update({ status: "open", completed_at: null, sync_dirty: true, done_checked_at: now }).eq("id", c.action_id);
    await db.from("completion_checks").update({ status: "reopened", decided_by: me.id, decided_at: now }).eq("id", checkId);
    await db.from("comments").insert({ action_id: c.action_id, author_id: me.id, body: `Reopened by ${me.name}: the Hub's evidence did not mean this was done.` });
    return "Reopened";
  }
  if (c.status !== "pending") throw new Error("Already decided");
  await db.from("completion_checks").update({ status: "kept", decided_by: me.id, decided_at: now }).eq("id", checkId);
  return "Kept open";
}
