// Delivery-risk radar (server only). Each morning, every open task due within RISK_WINDOW days (or overdue) is
// read against its recent updates, linked emails, open wait and plan, and rated on track / at risk / late, with
// the reason and the next step that would unblock it. A task that newly turns at risk / late queues a task
// notification to its owner (the only kind of email the Hub sends) and shows in the 7am update.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
export const RISK_WINDOW = 21;
const DAY = 86400_000;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };
const melb = (d = new Date()) => d.toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

export const daysBetween = (from: string, to: string) => Math.round((Date.parse(to.slice(0, 10)) - Date.parse(from.slice(0, 10))) / DAY);

// Which tasks to look at today: due inside the window (or overdue), and not already rated today
export function inWindow(a: { due_date: string | null; risk_checked_at: string | null }, today: string) {
  if (!a.due_date) return false;
  if (daysBetween(today, a.due_date) > RISK_WINDOW) return false;
  return !a.risk_checked_at || melb(new Date(a.risk_checked_at)) < today;
}

// Overdue is late whatever the model says; otherwise keep its verdict
export function finalRisk(verdict: "on_track" | "at_risk" | "late", due: string, today: string) {
  return due < today ? "late" : verdict === "late" ? "at_risk" : verdict;
}

// Owner hears about it only when it gets worse (on track -> at risk -> late), never twice for the same state
export function worsened(before: string | null, after: string) {
  const rank: Record<string, number> = { on_track: 0, at_risk: 1, late: 2 };
  return (rank[after] ?? 0) > (rank[before ?? "on_track"] ?? 0);
}

const Ratings = z.object({
  ratings: z.array(z.object({
    task_id: z.string(),
    risk: z.enum(["on_track", "at_risk", "late"]),
    note: z.string().describe("one sentence: why, citing the latest evidence and its date"),
    next_step: z.string().describe("the single next step that would unblock it, and who does it"),
  })),
});

type A = { id: string; title: string; description: string | null; due_date: string; priority: string; status: string; risk: string | null; risk_checked_at: string | null;
  assignee_id: string | null; created_at: string; market_id: string | null };

export async function assessRisk(db: Db, opts: { limit?: number; ids?: string[]; force?: boolean; quiet?: boolean } = {}) {
  const today = melb();
  const horizon = melb(new Date(Date.now() + RISK_WINDOW * DAY));
  const data = await selectAll((a, b) => {
    let q = db.from("actions").select("id,title,description,due_date,priority,status,risk,risk_checked_at,assignee_id,created_at,market_id")
      .not("status", "in", "(done,cancelled)").not("due_date", "is", null).lte("due_date", horizon);
    if (opts.ids) q = q.in("id", opts.ids);
    return q.order("due_date").order("id").range(a, b);
  });
  const todo = ((data ?? []) as A[]).filter((a) => opts.force || opts.ids || inWindow(a, today)).slice(0, opts.limit ?? 80);
  const stats = { checked: 0, on_track: 0, at_risk: 0, late: 0, newly: 0 };
  if (!todo.length) return stats;
  const [{ data: markets }, { data: people }] = await Promise.all([db.from("markets").select("id,code"), db.from("profiles").select("id,full_name")]);
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const who = (id: string | null) => people?.find((p) => p.id === id)?.full_name ?? "unassigned";
  const rules = await rulesFor(db, ["plans", "general"], { allMarkets: true });
  const client = new Anthropic();

  for (let i = 0; i < todo.length; i += 12) {
    const chunk = todo.slice(i, i + 12);
    const ids = chunk.map((a) => a.id);
    const [{ data: cm }, { data: em }, { data: wt }, { data: pl }, { data: gd }] = await Promise.all([
      db.from("comments").select("action_id,author_text,author_id,body,created_at").in("action_id", ids).order("created_at", { ascending: false }).limit(200),
      db.from("email_items").select("action_id,from_address,subject,summary,received_at").in("action_id", ids).order("received_at", { ascending: false }).limit(150),
      db.from("waits").select("action_id,party_name,waiting_for,since,chases,status").in("action_id", ids).neq("status", "resolved"),
      db.from("action_plans").select("action_id,created_at").in("action_id", ids),
      db.from("action_guidance").select("action_id,body,updated_at").in("action_id", ids).order("updated_at", { ascending: false }),
    ]);
    const blocks = chunk.map((a) => {
      const c = (cm ?? []).filter((x) => x.action_id === a.id).slice(0, 5);
      const e = (em ?? []).filter((x) => x.action_id === a.id).slice(0, 4);
      const w = (wt ?? []).find((x) => x.action_id === a.id);
      const last = [c[0]?.created_at, e[0]?.received_at].filter(Boolean).sort().pop() as string | undefined;
      return `### TASK ${a.id} (${code(a.market_id)}) - due ${a.due_date} (${daysBetween(today, a.due_date)} days), ${a.priority}, ${a.status}, owner ${who(a.assignee_id)}
${a.title}
${cut(a.description, 300)}
Plan written: ${(pl ?? []).some((x) => x.action_id === a.id) ? "yes" : "no"}. Last activity: ${last ? `${last.slice(0, 10)} (${daysBetween(last, today)} days ago)` : "none since it was created " + a.created_at.slice(0, 10)}.
${(gd ?? []).filter((g) => g.action_id === a.id).slice(0, 3).map((g) => `TEAM GUIDANCE (${String(g.updated_at).slice(0, 10)}, trust this over older evidence): ${cut(g.body, 300)}`).join("\n")}
${w ? `Waiting on ${w.party_name} since ${w.since} for: ${w.waiting_for} (${w.chases} chases${w.status === "escalate" ? ", needs escalating" : ""})` : "Not waiting on anyone recorded."}
Updates:${c.length ? "" : " none"}
${c.map((x) => `- ${String(x.created_at).slice(0, 10)} ${x.author_text ?? who(x.author_id)}: ${cut(x.body, 240).replace(/\s+/g, " ")}`).join("\n")}
Emails:${e.length ? "" : " none"}
${e.map((x) => `- ${String(x.received_at).slice(0, 10)} ${x.from_address ?? ""}: ${x.subject ?? ""} - ${cut(x.summary, 200)}`).join("\n")}`;
    });
    try {
      const msg = await client.beta.messages.stream({
        model: "claude-opus-5-5", max_tokens: 6000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
        output_config: { effort: "low", format: betaZodOutputFormat(Ratings) },
        messages: [{ role: "user", content: `${rules}You are the delivery-risk check for the Yo-Chi International Hub. Today is ${today}. For each task, judge whether it will be done by its due date:
- on_track: recent progress and enough time left, or it is a small job.
- at_risk: little or no recent progress for the time left, waiting on someone who has gone quiet, an unresolved blocker, or no plan close to the date.
- late: it cannot realistically be done by the date (or is already overdue).
Weigh how big the job is against the days left. Silence alone is NOT a risk for a task created in the last 7 days (many were only loaded into the Hub recently): rate those on the size of the job vs the days left, known blockers and open waits. Reserve at_risk for a real reason a person would act on. Cite the latest evidence with its date. The next step must be concrete: who does what.

${blocks.join("\n\n")}` }],
      }).finalMessage();
      if (msg.stop_reason === "refusal") continue;
      const r = Ratings.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
      const now = new Date().toISOString();
      for (const x of r.ratings) {
        const a = chunk.find((t) => t.id === x.task_id);
        if (!a) continue;
        const risk = finalRisk(x.risk, a.due_date, today);
        const worse = worsened(a.risk, risk);
        await db.from("actions").update({ risk, risk_note: cut(x.note, 500), risk_next_step: cut(x.next_step, 400), risk_checked_at: now,
          ...(worse ? { risk_since: now } : risk === "on_track" ? { risk_since: null } : {}) }).eq("id", a.id);
        if (worse && a.assignee_id && !opts.quiet) {
          await db.from("notify_outbox").insert({ kind: "at_risk", user_id: a.assignee_id, action_id: a.id, payload: { risk, note: cut(x.note, 300), next_step: cut(x.next_step, 300) } });
          stats.newly++;
        }
        stats.checked++; stats[risk]++;
      }
    } catch (e) {
      console.error("[risk]", e instanceof Error ? e.message : e);
    }
  }
  return stats;
}
