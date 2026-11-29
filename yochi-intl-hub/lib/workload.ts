// Workload and rebalancing.
//  loadGrid / weekStart are pure (shared with the Workload page).
//  proposeRebalance (server only): when a team member's next three weeks run over their capacity, propose moving
//  tasks to a teammate with room (within the team split) or pushing back a date that is not a compliance deadline;
//  tasks with no person (unassigned or a placeholder label) get an owner proposed. Suggestions go to Decisions as task tidy-ups.
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const DAY = 86400_000;

// Monday of the week containing iso (YYYY-MM-DD)
export function weekStart(iso: string) {
  const d = new Date(`${iso.slice(0, 10)}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
  return d.toISOString().slice(0, 10);
}
export const addDays = (iso: string, n: number) => new Date(Date.parse(`${iso.slice(0, 10)}T00:00:00Z`) + n * DAY).toISOString().slice(0, 10);

export type LoadTask = { assignee_id: string | null; due_date: string | null; risk?: string | null };
// per person: overdue count, then counts for each of the next `weeks` weeks (week 0 = this week, from today)
export function loadGrid(tasks: LoadTask[], today: string, weeks = 6) {
  const w0 = weekStart(today);
  const out = new Map<string, { overdue: number; weeks: number[]; next21: number; atRisk: number; open: number }>();
  const end21 = addDays(today, 21);
  for (const t of tasks) {
    const k = t.assignee_id ?? "none";
    const row = out.get(k) ?? { overdue: 0, weeks: Array(weeks).fill(0), next21: 0, atRisk: 0, open: 0 };
    row.open++;
    if (t.risk === "at_risk" || t.risk === "late") row.atRisk++;
    if (t.due_date) {
      if (t.due_date < today) row.overdue++;
      else {
        if (t.due_date <= end21) row.next21++;
        const i = Math.floor((Date.parse(weekStart(t.due_date)) - Date.parse(w0)) / (7 * DAY));
        if (i >= 0 && i < weeks) row.weeks[i]++;
      }
    }
    out.set(k, row);
  }
  return out;
}

// how far over capacity someone is across the next 21 days, rolling (overdue work counts too)
export function overBy(row: { overdue: number; next21: number }, capacity: number) {
  return row.overdue + row.next21 - capacity * 3;
}

// Is a suggested move safe? Compliance deadlines keep their dates; a new date must be later, and within six weeks
export function validMove(kind: string, t: { due_date: string | null; deadlineLinked: boolean }, newDate: string, today: string) {
  if (kind !== "move_date") return true;
  if (t.deadlineLinked || !/^\d{4}-\d{2}-\d{2}$/.test(newDate)) return false;
  const from = t.due_date && t.due_date > today ? t.due_date : today;
  return newDate > from && newDate <= addDays(today, 42);
}

export async function proposeRebalance(db: Db) {
  const { default: Anthropic } = await import("@anthropic-ai/sdk");
  const { betaZodOutputFormat } = await import("@anthropic-ai/sdk/helpers/beta/zod");
  const { z } = await import("zod");
  const { rulesFor } = await import("./learning");
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const [{ data: team }, { data: open }, { data: pending }, { data: dismissed }, { data: markets }] = await Promise.all([
    db.from("profiles").select("id,full_name,email,weekly_capacity").eq("is_active", true).not("weekly_capacity", "is", null),
    selectAll((a, b) => db.from("actions").select("id,title,stream,market_id,assignee_id,assignee_text,due_date,priority,risk,risk_note").not("status", "in", "(done,cancelled)").order("id").range(a, b)).then((data) => ({ data })),
    db.from("hygiene_findings").select("kind,action_id,assignee_id").eq("status", "pending"),
    db.from("hygiene_findings").select("kind,action_id").eq("status", "dismissed").in("kind", ["no_owner", "move_owner", "move_date"]).limit(500),
    db.from("markets").select("id,code"),
  ]);
  const stats = { proposed: 0, overloaded: [] as string[] };
  if (!team?.length || !open?.length) return stats;
  const grid = loadGrid(open, today);
  const horizon = addDays(today, 21);
  const over = team.filter((p) => grid.get(p.id) && overBy(grid.get(p.id)!, p.weekly_capacity!) > 0);
  stats.overloaded = over.map((p) => p.full_name ?? p.email);
  // tasks with no person: unassigned, or held under a label that isn't an outside adviser's email (adviser-owned work stays with them)
  const placeholder = open.filter((a) => !a.assignee_id && (!a.assignee_text || !a.assignee_text.includes("@"))).slice(0, 80);
  if (!over.length && !placeholder.length) return stats;

  const { data: evs } = await db.from("events").select("action_id").not("action_id", "is", null).not("obligation_id", "is", null);
  const deadline = new Set((evs ?? []).map((e) => e.action_id));
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const name = (id: string | null) => team.find((p) => p.id === id)?.full_name ?? "-";
  const loadLine = team.map((p) => { const r = grid.get(p.id); return `${p.full_name} <${p.email}>: capacity ${p.weekly_capacity}/week; overdue ${r?.overdue ?? 0}; due in the next 21 days ${r?.next21 ?? 0} (by calendar week ${r ? r.weeks.slice(0, 4).join("/") : "0"}); at risk ${r?.atRisk ?? 0}`; }).join("\n");
  const busy = open.filter((a) => over.some((p) => p.id === a.assignee_id) && a.due_date && a.due_date <= horizon);
  const row = (a: (typeof open)[number]) => `${a.id} | ${code(a.market_id)} | ${a.stream ?? "-"} | ${name(a.assignee_id) !== "-" ? name(a.assignee_id) : a.assignee_text ?? "-"} | due ${a.due_date ?? "none"} | ${deadline.has(a.id) ? "COMPLIANCE DEADLINE" : "movable"} | ${a.risk ?? "-"} | ${a.title}`;

  const Out = z.object({
    suggestions: z.array(z.object({
      kind: z.enum(["move_owner", "move_date", "no_owner"]),
      task_id: z.string(),
      owner_email: z.string().describe("move_owner / no_owner: the teammate to take it, else \"\""),
      due_date: z.string().describe("move_date: the new YYYY-MM-DD, else \"\""),
      reason: z.string().describe("one sentence a person can check: why this task, why this person or date"),
    })),
  });
  const rules = await rulesFor(db, ["plans", "general"], { allMarkets: true });
  const msg = await new Anthropic().beta.messages.stream({
    model: "claude-opus-5-5", max_tokens: 32000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "medium", format: betaZodOutputFormat(Out) },
    messages: [{ role: "user", content: `${rules}You balance the Yo-Chi international finance team's workload. Today is ${today}.
Team split (who should own what): Hollie Wang - international tax and SG/UK filings; Steven Thompson - USA; Shannon - other statutory and commercial; Krista - payroll; Peter Middleton - agreements and deals.

TEAM LOAD:
${loadLine}

1. For each OVERLOADED person (overdue + due in the next 21 days > 3 x weekly capacity), propose just enough moves to bring them near capacity:
   - move_owner: to a teammate with room whose part of the split the task fits (or who can plainly do it - e.g. Shannon for general statutory/commercial work). Prefer at-risk tasks that need hands, not ones mid-flight with an adviser.
   - move_date: only "movable" tasks (NEVER a COMPLIANCE DEADLINE), only internal work with no external date, to a later date within 6 weeks.
2. no_owner: for each task with NO PERSON (unassigned or a placeholder label), the right teammate per the split, keeping each person's load in mind.
Be selective: fewer, clearly right moves beat many. Skip anything you are unsure of.

OVERLOADED PEOPLE'S TASKS DUE IN THE NEXT 3 WEEKS (id | market | stream | owner | due | type | risk | title):
${busy.map(row).join("\n") || "none"}

TASKS WITH NO PERSON:
${placeholder.map(row).join("\n") || "none"}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  if (msg.stop_reason === "max_tokens") throw new Error("The answer was longer than the output limit (32,000 tokens) and was cut off");
  const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
  const seen = (rows: { kind: string; action_id: string }[] | null, k: string, id: string) => (rows ?? []).some((r) => r.kind === k && r.action_id === id);
  // projected load as moves are accepted (the model does not add up what it hands one person)
  const load = new Map(team.map((p) => [p.id, (grid.get(p.id)?.overdue ?? 0) + (grid.get(p.id)?.next21 ?? 0)]));
  for (const f of (pending ?? []) as { kind: string; action_id: string; assignee_id?: string | null }[]) if (f.assignee_id && load.has(f.assignee_id)) load.set(f.assignee_id, load.get(f.assignee_id)! + 1);
  for (const s of x.suggestions) {
    const a = open.find((t) => t.id === s.task_id);
    if (!a || seen(pending, s.kind, a.id) || seen(dismissed, s.kind, a.id)) continue;
    if ((pending ?? []).some((p) => p.action_id === a.id && ["move_owner", "move_date", "no_owner", "wrong_owner"].includes(p.kind))) continue;   // one change per task at a time
    const row: Record<string, unknown> = { kind: s.kind, action_id: a.id, reason: s.reason.slice(0, 500) };
    if (s.kind === "move_date") {
      if (!validMove(s.kind, { due_date: a.due_date, deadlineLinked: deadline.has(a.id) }, s.due_date, today)) continue;
      row.due_date = s.due_date;
    } else {
      const p = team.find((t) => t.email.toLowerCase() === s.owner_email.trim().toLowerCase());
      if (!p || p.id === a.assignee_id) continue;
      if (s.kind === "no_owner" && a.assignee_id) continue;
      const counts = !!a.due_date && a.due_date <= horizon;
      // a hand-over must not overload the receiver; a task with no owner still needs one, so it is only counted
      if (s.kind === "move_owner" && counts && load.get(p.id)! + 1 > p.weekly_capacity! * 3) continue;
      if (counts) { load.set(p.id, load.get(p.id)! + 1); if (a.assignee_id && load.has(a.assignee_id)) load.set(a.assignee_id, load.get(a.assignee_id)! - 1); }
      row.assignee_id = p.id;
    }
    const { error } = await db.from("hygiene_findings").insert(row);
    if (!error) { stats.proposed++; (pending ?? []).push({ kind: s.kind, action_id: a.id, assignee_id: (row.assignee_id as string) ?? null }); }
  }
  return stats;
}

// Every open task with no person gets an owner proposed (Decisions, task tidy-ups), following the team split and
// spreading the load. Separate from rebalancing, which is deliberately sparing; an unowned task always needs someone.
export async function proposeOwners(db: Db) {
  const { default: Anthropic } = await import("@anthropic-ai/sdk");
  const { betaZodOutputFormat } = await import("@anthropic-ai/sdk/helpers/beta/zod");
  const { z } = await import("zod");
  const { rulesFor } = await import("./learning");
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const [{ data: team }, { data: open }, { data: pending }, { data: dismissed }, { data: markets }] = await Promise.all([
    db.from("profiles").select("id,full_name,email,weekly_capacity").eq("is_active", true).not("weekly_capacity", "is", null),
    selectAll((a, b) => db.from("actions").select("id,title,description,stream,market_id,assignee_id,assignee_text,due_date,priority,risk").not("status", "in", "(done,cancelled)").order("id").range(a, b)).then((data) => ({ data })),
    db.from("hygiene_findings").select("kind,action_id").eq("status", "pending"),
    db.from("hygiene_findings").select("kind,action_id").eq("status", "dismissed").eq("kind", "no_owner").limit(500),
    db.from("markets").select("id,code"),
  ]);
  const stats = { proposed: 0 };
  if (!team?.length || !open?.length) return stats;
  const busy = new Set([...(pending ?? []), ...(dismissed ?? [])].filter((p) => ["no_owner", "wrong_owner", "move_owner"].includes(p.kind) || p.kind === "no_owner").map((p) => p.action_id));
  const todo = open.filter((a) => !a.assignee_id && (!a.assignee_text || !a.assignee_text.includes("@")) && !busy.has(a.id)).slice(0, 60);
  if (!todo.length) return stats;
  const grid = loadGrid(open, today);
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const Out = z.object({ owners: z.array(z.object({ task_id: z.string(), owner_email: z.string(), reason: z.string() })) });
  const rules = await rulesFor(db, ["plans", "general"], { allMarkets: true });
  const msg = await new Anthropic().beta.messages.stream({
    model: "claude-opus-5-5", max_tokens: 32000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "medium", format: betaZodOutputFormat(Out) },
    messages: [{ role: "user", content: `${rules}Give every task below an owner from the Yo-Chi international finance team. Today is ${today}.
Team split: Hollie Wang (holliew@yochi.com.au) - international tax and SG/UK filings; Steven Thompson (stevent@yochi.com.au) - USA; Shannon (shannonb@yochi.com.au) - other statutory, commercial, insurance and admin follow-up; Krista (kristal@yochi.com.au) - payroll; Peter Middleton (peterm@yochi.com.au) - agreements, deals, signing and decisions only he can make.
Where two people fit, prefer the one with more room. Only skip a task if it plainly belongs to an outside adviser or partner.

TEAM LOAD (due in the next 21 days / capacity per week):
${team.map((p) => `${p.full_name} <${p.email}>: ${(grid.get(p.id)?.overdue ?? 0) + (grid.get(p.id)?.next21 ?? 0)} due / ${p.weekly_capacity} a week`).join("\n")}

TASKS (id | market | stream | due | priority | title - detail):
${todo.map((a) => `${a.id} | ${code(a.market_id)} | ${a.stream ?? "-"} | ${a.due_date ?? "none"} | ${a.priority} | ${a.title} - ${String(a.description ?? "").slice(0, 160).replace(/\s+/g, " ")}`).join("\n")}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  if (msg.stop_reason === "max_tokens") throw new Error("The answer was longer than the output limit (32,000 tokens) and was cut off");
  const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
  for (const o of x.owners) {
    const a = todo.find((t) => t.id === o.task_id);
    const p = team.find((t) => t.email.toLowerCase() === o.owner_email.trim().toLowerCase());
    if (!a || !p) continue;
    const { error } = await db.from("hygiene_findings").insert({ kind: "no_owner", action_id: a.id, assignee_id: p.id, reason: o.reason.slice(0, 500) });
    if (!error) stats.proposed++;
  }
  return stats;
}
