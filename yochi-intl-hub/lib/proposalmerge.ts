// Proposal de-duplication (server only). One read over every pending email proposal and the existing tasks:
//  - repeats of the same piece of work fold into one proposal (the others become 'merged' into it)
//  - a proposal already covered by an existing task folds into that task (its email is linked there)
// Nothing is dismissed and nothing is created; any merge can be undone from the Email inbox.
import { claude, fallbackFor, modelFor } from "./ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };

const Merge = z.object({
  groups: z.array(z.object({
    keep_id: z.string().describe("the proposal to keep: the clearest, most complete wording"),
    duplicate_ids: z.array(z.string()).describe("other proposals for the same piece of work"),
    reason: z.string().describe("one short sentence: what the shared piece of work is"),
  })).describe("only groups of two or more proposals for the SAME deliverable"),
  covered: z.array(z.object({
    proposal_id: z.string(),
    task_id: z.string().describe("the existing task that already covers this work"),
    reason: z.string().describe("one short sentence a person can check"),
  })).describe("proposals whose work an existing task already covers"),
});
export type MergeResult = z.infer<typeof Merge>;
export type MergeOp = { id: string; into_proposal?: string; into_task?: string; reason: string };

// Turn the model's answer into safe operations: only known ids, no proposal used twice, a covered group goes into
// the task together, and a kept proposal is never itself folded into one of its duplicates.
export function planMerges(r: MergeResult, pendingIds: Set<string>, taskIds: Set<string>): MergeOp[] {
  const covered = new Map<string, { task: string; reason: string }>();
  for (const c of r.covered) if (pendingIds.has(c.proposal_id) && taskIds.has(c.task_id) && !covered.has(c.proposal_id)) covered.set(c.proposal_id, { task: c.task_id, reason: c.reason });
  const ops = new Map<string, MergeOp>();
  const used = new Set<string>();
  for (const g of r.groups) {
    if (!pendingIds.has(g.keep_id) || used.has(g.keep_id)) continue;
    const dups = [...new Set(g.duplicate_ids)].filter((d) => d !== g.keep_id && pendingIds.has(d) && !used.has(d));
    if (!dups.length) continue;
    const task = covered.get(g.keep_id) ?? dups.map((d) => covered.get(d)).find(Boolean);
    for (const id of [g.keep_id, ...dups]) used.add(id);
    if (task) for (const id of [g.keep_id, ...dups]) ops.set(id, { id, into_task: task.task, reason: task.reason });
    else for (const id of dups) ops.set(id, { id, into_proposal: g.keep_id, reason: g.reason });
  }
  for (const [id, c] of covered) if (!used.has(id)) { used.add(id); ops.set(id, { id, into_task: c.task, reason: c.reason }); }
  return [...ops.values()];
}

export async function mergeProposals(db: Db, opts: { dry?: boolean } = {}) {
  const [{ data: pend }, { data: tasks }, { data: markets }] = await Promise.all([
    db.from("proposals").select("id,market_id,title,description,reason,email_item_id,created_at").eq("status", "pending").order("created_at").limit(600),
    db.from("actions").select("id,market_id,title,status").neq("status", "cancelled").order("created_at", { ascending: false }).limit(1000),   // the latest 1,000 (one request returns at most 1,000 rows)
    db.from("markets").select("id,code"),
  ]);
  const stats = { pending: pend?.length ?? 0, into_proposal: 0, into_task: 0, ops: [] as MergeOp[] };
  if (!pend || pend.length < 2) return stats;
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const rules = await rulesFor(db, ["email_triage", "general"], { allMarkets: true });
  const pl = pend.map((p) => `${p.id} | ${code(p.market_id)} | ${p.title} | ${cut(`${p.description ?? ""} ${p.reason ?? ""}`, 220).replace(/\s+/g, " ")}`).join("\n");
  // done tasks count too: a proposal to file a return that has since been filed is covered
  const tl = (tasks ?? []).map((a) => `${a.id} | ${code(a.market_id)} | ${a.status} | ${a.title}`).join("\n");
  const msg = await claude("proposalmerge").beta.messages.stream({
    model: modelFor("proposalmerge"), max_tokens: 16000, ...fallbackFor(modelFor("proposalmerge")),
    output_config: { effort: "medium", format: betaZodOutputFormat(Merge) },
    messages: [{ role: "user", content: `${rules}You tidy the Yo-Chi International Hub's queue of tasks proposed from email. Many proposals repeat each other because the same issue came up in several emails.
1. groups: proposals for the SAME deliverable (same market or group-wide, same piece of work). Different periods (Q1 vs Q2 return), different entities, or one step vs the whole job are NOT duplicates. Keep the clearest, most complete one.
2. covered: proposals whose work an existing task already covers (open or done): same market and the same deliverable, not merely the same topic.
Be conservative: when unsure, leave it out. A person still decides on every proposal kept.

PENDING PROPOSALS (id | market | title | detail):
${pl}

EXISTING TASKS (id | market | status | title):
${tl}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  const r = Merge.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
  const ops = planMerges(r, new Set(pend.map((p) => p.id)), new Set((tasks ?? []).map((a) => a.id)));
  stats.ops = ops;
  stats.into_proposal = ops.filter((o) => o.into_proposal).length;
  stats.into_task = ops.filter((o) => o.into_task).length;
  if (opts.dry) return stats;
  const now = new Date().toISOString();
  for (const o of ops) {
    const p = pend.find((x) => x.id === o.id)!;
    if (o.into_proposal) {
      await db.from("proposals").update({ status: "merged", merged_into: o.into_proposal, merge_reason: cut(o.reason, 400), decided_at: now }).eq("id", o.id).eq("status", "pending");
    } else if (o.into_task) {
      await db.from("proposals").update({ status: "merged", action_id: o.into_task, merge_reason: cut(o.reason, 400), decided_at: now }).eq("id", o.id).eq("status", "pending");
      // the email becomes part of the task's history (unless it is already on another task)
      if (p.email_item_id) await db.from("email_items").update({ action_id: o.into_task }).eq("id", p.email_item_id).is("action_id", null);
    }
  }
  return stats;
}

// Undo a merge (or a "resolved"): the proposal goes back to pending (and its email comes off the task it was folded into)
export async function unmergeProposal(db: Db, id: string) {
  const { data: p } = await db.from("proposals").select("id,status,action_id,email_item_id").eq("id", id).single();
  if (!p || !["merged", "resolved"].includes(p.status)) throw new Error("Not a merged or resolved proposal");
  if (p.status === "merged" && p.action_id && p.email_item_id) await db.from("email_items").update({ action_id: null }).eq("id", p.email_item_id).eq("action_id", p.action_id);
  await db.from("proposals").update({ status: "pending", merged_into: null, action_id: null, merge_reason: null, decided_at: null, decided_by: null, triage: null, triaged_at: null }).eq("id", id);
}

// A kept proposal was approved: the emails folded into it follow it onto the new task
export async function followKeeper(db: Db, keepId: string, actionId: string) {
  const { data: kids } = await db.from("proposals").select("id,email_item_id").eq("merged_into", keepId).eq("status", "merged");
  for (const k of kids ?? []) {
    await db.from("proposals").update({ action_id: actionId }).eq("id", k.id);
    if (k.email_item_id) await db.from("email_items").update({ action_id: actionId }).eq("id", k.email_item_id).is("action_id", null);
  }
  return kids?.length ?? 0;
}
