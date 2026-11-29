// Task tidy-ups (server only). Each morning one read over every open task proposes fixes - duplicates, wrong
// market, missing stream, missing due date, owner outside the team split - as Decisions. A person accepts or
// dismisses each; accepting applies it (a duplicate is merged into the task kept, with all its history).
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };

const Tidy = z.object({
  findings: z.array(z.object({
    kind: z.enum(["duplicate", "wrong_market", "no_due", "no_stream", "wrong_owner"]),
    task_id: z.string().describe("the task to change (for duplicate: the one to merge away)"),
    keep_task_id: z.string().describe("duplicate only: the task to keep, else \"\""),
    market_code: z.string().describe("wrong_market: the right market code (\"GROUP\" for group-wide), else \"\""),
    stream: z.string().describe("no_stream: the stream code, else \"\""),
    owner_email: z.string().describe("wrong_owner: the right owner's email, else \"\""),
    due_date: z.string().describe("no_due: YYYY-MM-DD, else \"\""),
    reason: z.string().describe("one sentence a person can check quickly"),
  })).describe("only clear problems; empty if the task list is tidy"),
});

// Which task to keep when two are duplicates: the one linked to Asana, then the one with more history, then the older
export function pickKeeper<T extends { id: string; asana_gid: string | null; created_at: string; history: number }>(a: T, b: T) {
  if (!!a.asana_gid !== !!b.asana_gid) return a.asana_gid ? a : b;
  if (a.history !== b.history) return a.history > b.history ? a : b;
  return a.created_at <= b.created_at ? a : b;
}

export async function findTidyUps(db: Db) {
  const [{ data: open }, { data: markets }, { data: streams }, { data: people }, { data: pending }, { data: dismissed }] = await Promise.all([
    selectAll((a, b) => db.from("actions").select("id,title,description,market_id,stream,assignee_id,assignee_text,due_date,created_at,asana_gid").not("status", "in", "(done,cancelled)").order("id").range(a, b)).then((data) => ({ data })),
    db.from("markets").select("id,code,name").eq("is_active", true),
    db.from("streams").select("code,name"),
    db.from("profiles").select("id,full_name,email").eq("is_active", true),
    db.from("hygiene_findings").select("kind,action_id").eq("status", "pending"),
    db.from("hygiene_findings").select("kind,action_id,other_action_id,reason").eq("status", "dismissed").limit(500),
  ]);
  if (!open?.length) return { proposed: 0 };
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const who = (id: string | null) => people?.find((p) => p.id === id)?.email ?? "";
  const rules = await rulesFor(db, ["general", "plans"], { allMarkets: true });
  const list = open.map((a) => `${a.id} | ${code(a.market_id)} | ${a.stream ?? "-"} | ${who(a.assignee_id) || a.assignee_text || "-"} | due ${a.due_date ?? "NONE"} | ${a.title} | ${cut(a.description, 160).replace(/\s+/g, " ")}`).join("\n");
  const msg = await new Anthropic().beta.messages.stream({
    model: "claude-opus-5-5", max_tokens: 32000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "medium", format: betaZodOutputFormat(Tidy) },
    messages: [{ role: "user", content: `${rules}You keep the Yo-Chi International Hub's open-task list tidy. Today is ${new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" })}.
Find only CLEAR problems:
- duplicate: two tasks for the same piece of work (same market, same deliverable). Not: recurring tasks for different periods, or a parent task and a sub-step.
- wrong_market: the title/detail plainly names another market than the one it is filed under (e.g. Singapore WHT filed under US-TX).
- no_stream: stream is "-" - give the stream.
- no_due: due is NONE - suggest a realistic date from the detail (a stated deadline, or the market's known dates); skip if nothing supports a date.
- wrong_owner: owner plainly outside the team split - Hollie Wang (holliew@yochi.com.au): international tax and SG/UK filings; Steven Thompson (stevent@yochi.com.au): USA; Shannon (shannonb@yochi.com.au): other statutory and commercial; Krista (kristal@yochi.com.au): payroll; Peter Middleton (peterm@yochi.com.au): agreements and deals. Only flag obvious mismatches.
Markets: ${(markets ?? []).map((m) => `${m.code}=${m.name}`).join("; ")}. Streams: ${(streams ?? []).map((s) => `${s.code}=${s.name}`).join("; ")}.
People already said NO to these suggestions - do not repeat them: ${JSON.stringify((dismissed ?? []).map((d) => ({ kind: d.kind, task: d.action_id, other: d.other_action_id, reason: cut(d.reason, 120) })))}

OPEN TASKS (id | market | stream | owner | due | title | detail):
${list}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  if (msg.stop_reason === "max_tokens") throw new Error("The answer was longer than the output limit (32,000 tokens) and was cut off");
  const x = Tidy.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));

  const ids = new Set(open.map((a) => a.id));
  const isPending = (k: string, id: string) => (pending ?? []).some((p) => p.kind === k && p.action_id === id);
  const wasDismissed = (k: string, id: string, other: string | null) => (dismissed ?? []).some((d) => d.kind === k && d.action_id === id && (d.other_action_id ?? null) === other);
  let proposed = 0;
  for (const f of x.findings) {
    if (!ids.has(f.task_id)) continue;
    const row: Record<string, unknown> = { kind: f.kind, action_id: f.task_id, reason: cut(f.reason, 500) };
    if (f.kind === "duplicate") {
      if (!ids.has(f.keep_task_id) || f.keep_task_id === f.task_id) continue;
      // keep the better-linked task whichever way round the model put them
      const [a, b] = [open.find((t) => t.id === f.task_id)!, open.find((t) => t.id === f.keep_task_id)!];
      const hist = async (id: string) => (await db.from("comments").select("id", { count: "exact", head: true }).eq("action_id", id)).count ?? 0;
      const keep = pickKeeper({ ...a, history: await hist(a.id) }, { ...b, history: await hist(b.id) });
      const drop = keep.id === a.id ? b : a;
      if (isPending("duplicate", keep.id) || isPending("duplicate", drop.id)) continue;   // one merge at a time per pair
      row.action_id = drop.id; row.other_action_id = keep.id;
    } else if (f.kind === "wrong_market") {
      const m = f.market_code.toUpperCase() === "GROUP" ? null : markets?.find((mm) => mm.code.toUpperCase() === f.market_code.trim().toUpperCase());
      if (m === undefined) continue;
      if ((m?.id ?? null) === open.find((t) => t.id === f.task_id)!.market_id) continue;
      row.market_id = m?.id ?? null;
    } else if (f.kind === "no_stream") {
      if (!(streams ?? []).some((s) => s.code === f.stream)) continue;
      row.stream = f.stream;
    } else if (f.kind === "no_due") {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(f.due_date)) continue;
      row.due_date = f.due_date;
    } else if (f.kind === "wrong_owner") {
      const p = people?.find((pp) => pp.email?.toLowerCase() === f.owner_email.trim().toLowerCase());
      if (!p) continue;
      row.assignee_id = p.id;
    }
    if (isPending(f.kind, row.action_id as string) || wasDismissed(f.kind, row.action_id as string, (row.other_action_id as string) ?? null)) continue;
    const { error } = await db.from("hygiene_findings").insert(row);
    if (!error) proposed++;
  }
  return { proposed };
}

// Move everything attached to one task onto another, then close the duplicate (it also completes in Asana).
async function mergeInto(db: Db, dropId: string, keepId: string, who: string) {
  const move = (table: string) => db.from(table).update({ action_id: keepId }).eq("action_id", dropId);
  await Promise.all(["comments", "action_guidance", "action_plans", "email_items", "email_drafts", "agent_runs", "completion_checks", "routines", "notify_outbox"].map(move));
  await db.from("events").update({ action_id: keepId }).eq("action_id", dropId);
  await db.from("proposals").update({ action_id: keepId }).eq("action_id", dropId);
  // documents: (document, action) is unique - add the links the kept task lacks, then drop the old ones
  const { data: links } = await db.from("document_links").select("document_id").eq("action_id", dropId);
  for (const l of links ?? []) await db.from("document_links").upsert({ document_id: l.document_id, action_id: keepId }, { onConflict: "document_id,action_id", ignoreDuplicates: true });
  await db.from("document_links").delete().eq("action_id", dropId);
  // one open wait per task: keep the kept task's, else move the duplicate's
  const { data: keepWait } = await db.from("waits").select("id").eq("action_id", keepId).neq("status", "resolved").maybeSingle();
  if (keepWait) await db.from("waits").update({ status: "resolved", resolved_at: new Date().toISOString() }).eq("action_id", dropId).neq("status", "resolved");
  else await db.from("waits").update({ action_id: keepId }).eq("action_id", dropId);
  const { data: keep } = await db.from("actions").select("title").eq("id", keepId).single();
  await db.from("comments").insert({ action_id: dropId, author_text: "Hub (tidy-up)", body: `Merged into "${keep?.title}" by ${who}; its updates, plans, emails and documents moved there.` });
  await db.from("actions").update({ status: "cancelled", sync_dirty: true }).eq("id", dropId);
}

export async function decideTidyUp(db: Db, id: string, decision: "accept" | "keep", me: { id: string; name: string }) {
  const { data: f } = await db.from("hygiene_findings").select("*").eq("id", id).single();
  if (!f) throw new Error("Not found");
  if (f.status !== "pending") throw new Error("Already decided");
  const now = new Date().toISOString();
  if (decision === "keep") {
    await db.from("hygiene_findings").update({ status: "dismissed", decided_by: me.id, decided_at: now }).eq("id", id);
    return "Left as it is";
  }
  let result = "Done";
  if (f.kind === "duplicate") { await mergeInto(db, f.action_id, f.other_action_id, me.name); result = "Merged"; }
  else {
    const patch = f.kind === "wrong_market" ? { market_id: f.market_id } : f.kind === "no_stream" ? { stream: f.stream } : f.kind === "no_due" || f.kind === "move_date" ? { due_date: f.due_date }
      : { assignee_id: f.assignee_id, assignee_text: null };
    await db.from("actions").update({ ...patch, sync_dirty: true }).eq("id", f.action_id);
    // a task raised from a compliance obligation: fix the obligation and its calendar too, or next period's task repeats the mistake
    // (a workload move_owner is for this task only; wrong_owner / no_owner also fix who owns the obligation)
    if (f.kind === "wrong_market" || f.kind === "wrong_owner" || f.kind === "no_owner") {
      const { data: evs } = await db.from("events").select("obligation_id").eq("action_id", f.action_id).not("obligation_id", "is", null).limit(1);
      const ob = evs?.[0]?.obligation_id;
      if (ob) {
        if (f.kind === "wrong_market") {
          await db.from("obligations").update({ market_id: f.market_id }).eq("id", ob);
          await db.from("events").update({ market_id: f.market_id }).eq("obligation_id", ob);
          await db.from("actions").update({ market_id: f.market_id, sync_dirty: true }).in("id", ((await db.from("events").select("action_id").eq("obligation_id", ob).not("action_id", "is", null)).data ?? []).map((e) => e.action_id));
        } else await db.from("obligations").update({ owner_id: f.assignee_id, owner_text: null }).eq("id", ob);
      }
    }
    if (f.kind === "move_owner" || f.kind === "move_date" || f.kind === "no_owner") {
      await db.from("comments").insert({ action_id: f.action_id, author_text: "Hub (workload)", body: `${f.kind === "move_date" ? `Due date moved to ${f.due_date}` : "Owner changed"} by ${me.name} to balance the team's workload: ${f.reason}` });
    }
    result = { wrong_market: "Re-filed", no_stream: "Stream set", no_due: "Due date set", wrong_owner: "Owner changed", no_owner: "Owner set", move_owner: "Moved", move_date: "Date moved" }[f.kind as string] ?? "Done";
  }
  await db.from("hygiene_findings").update({ status: "applied", decided_by: me.id, decided_at: now }).eq("id", id);
  return result;
}
