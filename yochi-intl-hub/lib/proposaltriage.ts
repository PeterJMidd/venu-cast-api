// Stale-proposal check and bulk decisions (server only).
//  triageProposals: for each pending proposal, the later emails and tasks for the same market are read and the
//                   proposal is flagged resolved / current / unclear, with the email relied on. Flags only -
//                   nothing changes until a person clears it.
//  decideProposals: approve / mark resolved / dismiss many proposals at once (the inbox's bulk bar).
import { claude, fallbackFor, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";
import { followKeeper } from "./proposalmerge";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };

const STOP = new Set("about after again against also and any are before being both but can could does each from have into just more most must need next only other over same should some such than that their them then there these they this those through under until upon very what when where which while will with would your yochi yo-chi confirm send provide review follow obtain arrange check agree update ensure".split(" "));
// the words that identify a piece of work (names, numbers, places), used to find later emails about it
export function keywords(text: string) {
  return [...new Set(text.toLowerCase().replace(/[^a-z0-9$£.\- ]/g, " ").split(/\s+/).map((w) => w.replace(/^[.\-]+|[.\-]+$/g, ""))
    .filter((w) => (w.length >= 4 || /\d/.test(w)) && !STOP.has(w)))];
}
export function overlap(words: string[], text: string) {
  const t = text.toLowerCase();
  return words.reduce((n, w) => n + (t.includes(w) ? (/\d/.test(w) ? 2 : 1) : 0), 0);
}

const Verdicts = z.object({
  verdicts: z.array(z.object({
    proposal_id: z.string(),
    verdict: z.enum(["resolved", "current", "unclear"]),
    evidence_email_id: z.string().describe("the later email that shows it, else \"\""),
    note: z.string().describe("one sentence a person can check: what happened since"),
  })),
});

type P = { id: string; market_id: string | null; title: string; description: string | null; reason: string | null; created_at: string; email_items: { received_at: string | null } | null };
type E = { id: string; market_id: string | null; subject: string | null; summary: string | null; from_address: string | null; received_at: string | null };

export async function triageProposals(db: Db, opts: { limit?: number; batch?: number; ids?: string[] } = {}) {
  const stale = new Date(Date.now() - 7 * 86400_000).toISOString();   // a 'current' verdict is looked at again after a week
  let q = db.from("proposals").select("id,market_id,title,description,reason,created_at,email_items:email_items!proposals_email_item_id_fkey(received_at)").eq("status", "pending");
  q = opts.ids ? q.in("id", opts.ids) : q.or(`triaged_at.is.null,and(triage.neq.resolved,triaged_at.lt.${stale})`);
  const { data } = await q.order("created_at").limit(opts.limit ?? 40);
  const props = (data ?? []) as unknown as P[];
  const stats = { checked: 0, resolved: 0, current: 0, unclear: 0 };
  if (!props.length) return stats;
  const [{ data: markets }, { data: tasks }] = await Promise.all([
    db.from("markets").select("id,code"),
    selectAll((a, b) => db.from("actions").select("id,market_id,title,status,completed_at").neq("status", "cancelled").order("id").range(a, b)).then((data) => ({ data })),
  ]);
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const rules = await rulesFor(db, ["email_triage", "general"], { allMarkets: true });
  const client = claude("proposaltriage");
  const size = opts.batch ?? 12;
  for (let i = 0; i < props.length; i += size) {
    const chunk = props.slice(i, i + size);
    const blocks: string[] = [];
    const known = new Set<string>();
    for (const p of chunk) {
      const since = p.email_items?.received_at ?? p.created_at;
      let eq = db.from("email_items").select("id,market_id,subject,summary,from_address,received_at").gt("received_at", since).neq("status", "dismissed").order("received_at", { ascending: false }).limit(400);
      eq = p.market_id ? eq.eq("market_id", p.market_id) : eq.is("market_id", null);
      const { data: later } = await eq;
      const words = keywords(`${p.title} ${p.description ?? ""}`);
      const top = ((later ?? []) as E[]).map((e) => ({ e, s: overlap(words, `${e.subject ?? ""} ${e.summary ?? ""}`) })).filter((x) => x.s >= 2)
        .sort((a, b) => b.s - a.s).slice(0, 8).map((x) => x.e).sort((a, b) => String(a.received_at).localeCompare(String(b.received_at)));
      for (const e of top) known.add(e.id);
      const tk = (tasks ?? []).filter((t) => t.market_id === p.market_id).map((t) => ({ t, s: overlap(words, t.title) })).filter((x) => x.s >= 2).sort((a, b) => b.s - a.s).slice(0, 4);
      blocks.push(`### PROPOSAL ${p.id} (${code(p.market_id)}), raised ${since.slice(0, 10)}
${p.title}
${cut(p.description, 400)}
Why: ${cut(p.reason, 300)}
Later emails:${top.length ? "" : " none found"}
${top.map((e) => `- [${e.id}] ${String(e.received_at).slice(0, 10)} ${e.from_address ?? ""}: ${e.subject ?? ""} - ${cut(e.summary, 300)}`).join("\n")}
Related tasks:${tk.length ? "" : " none"}
${tk.map(({ t }) => `- ${t.status}${t.completed_at ? ` (${String(t.completed_at).slice(0, 10)})` : ""}: ${t.title}`).join("\n")}`);
    }
    try {
      const msg = await client.beta.messages.stream({
        model: modelFor("proposaltriage"), max_tokens: 6000, ...fallbackFor(modelFor("proposaltriage")),
        output_config: { effort: "low", format: betaZodOutputFormat(Verdicts) },
        messages: [{ role: "user", content: `${rules}Each proposal below is a task suggested from an older Yo-Chi international email. From the LATER emails and related tasks shown, decide whether the work is still outstanding:
- resolved: a later email or a done task clearly shows it was done, answered, superseded or dropped. Cite the email.
- current: still open (no sign it was done, or later emails show it is still being chased).
- unclear: the evidence points both ways.
Say resolved only on clear evidence. Today is ${new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" })}.

${blocks.join("\n\n")}` }],
      }).finalMessage();
      if (msg.stop_reason === "refusal") continue;
      const v = Verdicts.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
      const now = new Date().toISOString();
      for (const x of v.verdicts) {
        if (!chunk.some((p) => p.id === x.proposal_id)) continue;
        await db.from("proposals").update({ triage: x.verdict, triage_note: cut(x.note, 500), triage_email_id: known.has(x.evidence_email_id) ? x.evidence_email_id : null, triaged_at: now }).eq("id", x.proposal_id);
        stats.checked++; stats[x.verdict]++;
      }
    } catch (e) {
      console.error("[triage]", e instanceof Error ? e.message : e);
    }
  }
  return stats;
}

// Bulk decision from the inbox. Approve creates each task from the proposal as suggested (owner, date, market).
export async function decideProposals(db: Db, ids: string[], decision: "approve" | "resolved" | "dismiss", me: { id: string }) {
  const out = { done: 0, tasks: 0 };
  const now = new Date().toISOString();
  for (let i = 0; i < ids.length; i += 150) {
    const { data } = await db.from("proposals").select("*, email_items:email_items!proposals_email_item_id_fkey(summary,web_link,from_name,attachments)").in("id", ids.slice(i, i + 150)).eq("status", "pending");
    for (const p of data ?? []) {
      let action_id: string | null = null;
      if (decision === "approve") {
        const em = p.email_items as { summary: string | null; web_link: string | null; from_name: string | null; attachments: { document_id: string }[] | null } | null;
        const { data: a, error } = await db.from("actions").insert({
          title: p.title, description: [p.description, em?.summary && `From email: ${em.summary}`].filter(Boolean).join("\n\n"),
          market_id: p.market_id, stream: p.stream, assignee_id: p.suggested_assignee_id, due_date: p.suggested_due, priority: p.priority,
          source: "email", source_ref: em?.web_link ?? null, requested_by: em?.from_name ?? null, sync_dirty: true,
        }).select("id").single();
        if (error || !a) continue;
        action_id = a.id;
        for (const d of em?.attachments ?? []) await db.from("document_links").upsert({ document_id: d.document_id, action_id: a.id }, { onConflict: "document_id,action_id", ignoreDuplicates: true });
        if (p.email_item_id) await db.from("email_items").update({ action_id: a.id, status: "actioned" }).eq("id", p.email_item_id).is("action_id", null);
        await followKeeper(db, p.id, a.id);
        out.tasks++;
      }
      await db.from("proposals").update({ status: decision === "approve" ? "approved" : decision === "resolved" ? "resolved" : "dismissed", action_id, decided_by: me.id, decided_at: now }).eq("id", p.id);
      out.done++;
    }
  }
  return out;
}
