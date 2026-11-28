// Ask the Hub (server only): answer a free-text question with a researched,
// sourced status update. Uses the same engine as the task agent, scoped to
// what the person asking is allowed to see.
import Anthropic from "@anthropic-ai/sdk";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";

type Db = ReturnType<typeof sbAdmin>;

const FORMAT = `You are answering a question asked in the Yo-Chi International Hub.
Answer first, in 1-3 sentences, then the supporting detail. Use short markdown sections only where they help, for example:
## Answer
## Where things stand
## What's next / who owns it
## Sources and gaps
Use the Hub snapshot below first, then the tools (search_hub, search_sharepoint, the data lake, web_search${""}) to fill gaps. Name owners and dates. If the evidence is thin or conflicting, say so plainly.`;

export async function answerQuestion(db: Db, questionId: string) {
  const { data: q } = await db.from("questions").select("*").eq("id", questionId).single();
  if (!q) return;
  const steps: { tool: string; input: unknown }[] = [];
  const sources: { kind: string; title: string; url?: string }[] = [];
  try {
    const { data: me } = await db.from("profiles").select("role,all_markets").eq("id", q.asked_by).single();
    const isAdmin = me?.role === "admin";
    const { data: markets } = await db.from("markets").select("id,code,name,stage,rag,partner_name,summary,next_milestone,next_milestone_date").eq("is_active", true).eq("confirmed", true).order("sort");
    let visible = (markets ?? []).map((m) => m.id);
    if (!isAdmin && !me?.all_markets) {
      const { data: acc } = await db.from("market_access").select("market_id").eq("user_id", q.asked_by);
      visible = (acc ?? []).map((a) => a.market_id);
    }
    const seen = (id: string | null) => id === null || visible.includes(id);
    const focus = q.market_id && seen(q.market_id) ? q.market_id : null;

    const [{ data: actions }, { data: issues }, { data: people }, { data: events }] = await Promise.all([
      db.from("actions").select("title,status,due_date,market_id,assignee_id,assignee_text,priority,requested_by").not("status", "in", "(done,cancelled)").limit(800),
      db.from("issues").select("title,severity,status,market_id").neq("status", "resolved").limit(100),
      db.from("profiles").select("id,full_name,email").eq("is_active", true),
      db.from("events").select("title,starts_on,market_id").gte("starts_on", new Date().toISOString().slice(0, 10)).order("starts_on").limit(60),
    ]);
    const name = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
    const who = (a: { assignee_id: string | null; assignee_text: string | null }) =>
      people?.find((p) => p.id === a.assignee_id)?.full_name ?? a.assignee_text ?? "unassigned";
    const scopedActions = (actions ?? []).filter((a) => seen(a.market_id) && (!focus || a.market_id === focus));
    const snapshot = `TODAY: ${new Date().toISOString().slice(0, 10)}
MARKETS: ${JSON.stringify((markets ?? []).filter((m) => visible.includes(m.id) && (!focus || m.id === focus)))}
OPEN ACTIONS (${scopedActions.length}): ${scopedActions.slice(0, 250).map((a) => `[${name(a.market_id)}] ${a.title} | ${a.status} | due ${a.due_date ?? "-"} | ${who(a)}${a.requested_by ? ` | asked by ${a.requested_by}` : ""}`).join("\n")}
OPEN ISSUES: ${JSON.stringify((issues ?? []).filter((i) => seen(i.market_id) && (!focus || i.market_id === focus)).map((i) => ({ ...i, market_id: name(i.market_id) })))}
UPCOMING DATES: ${JSON.stringify((events ?? []).filter((e) => seen(e.market_id) && (!focus || e.market_id === focus)).slice(0, 40).map((e) => ({ ...e, market_id: name(e.market_id) })))}`;

    const task = `QUESTION: ${q.question}\n\n${FORMAT}${isAdmin ? "\nYou may also use search_emails for what arrived by email." : ""}\n\n${snapshot}`;
    const answer = await agentLoop(task, "ask", {
      run: null, action: null, visibleMarkets: visible, isAdmin, marketCode: focus ? name(focus) : null, sources,
    }, steps, db);
    const uniq = [...new Map(sources.map((s) => [s.url ?? s.title, s])).values()].slice(0, 30);
    await db.from("questions").update({ status: "answered", answer, sources: uniq, answered_at: new Date().toISOString() }).eq("id", questionId);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("questions").update({ status: "failed", error: msg.slice(0, 500), answered_at: new Date().toISOString() }).eq("id", questionId);
  }
}
