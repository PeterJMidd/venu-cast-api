// The learning loop (server only). Every morning it reads what people did with the Hub's output since
// the last run, and turns the corrections into "house rules" that every later plan, draft, email triage
// and document review must follow:
//   - plans a person rewrote (agent plan vs the person's version)
//   - email drafts used or discarded
//   - tasks proposed from email that were approved (and how they were adjusted) or dismissed
//   - document / compliance / fee findings accepted or set aside
//   - guidance notes people wrote on single tasks (generalised where they apply more widely)
// Rules are kept in intl.learned_rules; admins can edit or retire them on the Learning page.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
export const SCOPES = ["plans", "drafts", "email_triage", "documents", "compliance", "general"] as const;
export type Scope = (typeof SCOPES)[number];
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };
// decisions Claude made on Peter's instruction (bulk triage) - recorded, but never treated as the team's judgement
export const DELEGATED = /by Claude for /i;
export const decidedAt = (d: string | null | undefined) => /at (\d{4}-\d{2}-\d{2}T[\d:.]+Z?)$/.exec(d ?? "")?.[1] ?? null;

// ---------------------------------------------------------------- the rules, for prompts
type RuleRow = { market_id: string | null; stream: string | null };
// a rule with no market/stream applies everywhere; a market rule only to that market (unless allMarkets, where it is tagged instead)
export function fitRules<T extends RuleRow>(rows: T[], opts: { marketId?: string | null; stream?: string | null; allMarkets?: boolean }) {
  return rows.filter((r) => (opts.allMarkets || !r.market_id || r.market_id === opts.marketId) && (!r.stream || !opts.stream || r.stream === opts.stream)).slice(0, 30);
}
// Active rules for the given scopes, narrowed to a market/stream when known (rules with no market/stream apply everywhere).
export async function rulesFor(db: Db, scopes: Scope[], opts: { marketId?: string | null; stream?: string | null; allMarkets?: boolean } = {}) {
  const { data } = await db.from("learned_rules").select("rule,scope,market_id,stream,signals,markets(code)").eq("status", "active").in("scope", scopes)
    .order("signals", { ascending: false }).limit(80);
  const rows = (data ?? []) as unknown as { rule: string; scope: string; market_id: string | null; stream: string | null; signals: number; markets: { code: string } | null }[];
  const fit = fitRules(rows, opts);
  if (!fit.length) return "";
  return `HOUSE RULES LEARNED FROM HOW THE TEAM CORRECTED EARLIER WORK (follow them; a person's guidance on a specific task still wins):\n${
    fit.map((r) => `- ${r.markets?.code ? `[${r.markets.code}] ` : ""}${r.stream ? `(${r.stream}) ` : ""}${r.rule}`).join("\n")}\n`;
}

// ---------------------------------------------------------------- signals
export async function gatherSignals(db: Db, since: string) {
  const [{ data: mk }, { data: people }] = await Promise.all([
    db.from("markets").select("id,code"), db.from("profiles").select("id,full_name,email"),
  ]);
  const code = (id: string | null | undefined) => mk?.find((m) => m.id === id)?.code ?? "GROUP";
  const who = (id: string | null | undefined) => { const p = people?.find((x) => x.id === id); return p?.full_name ?? p?.email ?? "someone"; };

  // 1. plans a person rewrote: pair with the plan they replaced
  const { data: edited } = await db.from("action_plans").select("action_id,body,created_by,created_at,updated_at,actions(title,market_id,stream)")
    .eq("source", "edited").gte("updated_at", since).order("updated_at", { ascending: false }).limit(15);
  const plan_rewrites = [];
  for (const e of (edited ?? []) as unknown as { action_id: string; body: string; created_by: string | null; created_at: string; actions: { title: string; market_id: string | null; stream: string | null } | null }[]) {
    const { data: before } = await db.from("action_plans").select("body,source").eq("action_id", e.action_id).neq("source", "edited")
      .lt("created_at", e.created_at).order("created_at", { ascending: false }).limit(1).maybeSingle();
    if (!before || before.body.trim() === e.body.trim()) continue;
    plan_rewrites.push({ action_id: e.action_id, task: e.actions?.title, market: code(e.actions?.market_id), stream: e.actions?.stream ?? "",
      by: who(e.created_by), hub_plan: cut(before.body, 2500), person_version: cut(e.body, 2500) });
  }

  // 2. drafts used / discarded
  const { data: drafts } = await db.from("email_drafts").select("kind,subject,to_addresses,body,original_subject,original_body,status,decided_at,actions(title,market_id)")
    .in("status", ["used", "discarded"]).gte("decided_at", since).limit(40);
  const draft_outcomes = ((drafts ?? []) as unknown as { kind: string; subject: string; to_addresses: string | null; body: string; original_subject: string | null; original_body: string | null; status: string; actions: { title: string; market_id: string | null } | null }[])
    .map((d) => ({ outcome: d.status, kind: d.kind, task: d.actions?.title, market: code(d.actions?.market_id), to: d.to_addresses ?? "",
      ...(d.original_body && d.original_body !== d.body
        ? { edited_by_person: true, hub_subject: d.original_subject ?? d.subject, hub_body: cut(d.original_body, 1500), sent_subject: d.subject, sent_body: cut(d.body, 1500) }
        : { subject: d.subject, body: cut(d.body, 700) }) }));

  // 3. tasks proposed from email: dismissed, or approved (and how they were changed)
  const { data: props } = await db.from("proposals").select("title,description,reason,priority,status,suggested_due,suggested_assignee_id,market_id,action_id,decided_by")
    .in("status", ["approved", "dismissed"]).gte("decided_at", since).limit(60);
  const ids = (props ?? []).map((p) => p.action_id).filter(Boolean) as string[];
  const { data: made } = ids.length ? await db.from("actions").select("id,title,due_date,assignee_id,priority,market_id").in("id", ids) : { data: [] };
  const proposal_outcomes = (props ?? []).map((p) => {
    const a = made?.find((x) => x.id === p.action_id);
    const changes = a ? [a.title !== p.title ? `title -> "${a.title}"` : "", a.due_date !== p.suggested_due ? `due ${p.suggested_due ?? "none"} -> ${a.due_date ?? "none"}` : "",
      a.assignee_id !== p.suggested_assignee_id ? `owner ${who(p.suggested_assignee_id)} -> ${who(a.assignee_id)}` : "", a.priority !== p.priority ? `priority ${p.priority} -> ${a.priority}` : "",
      a.market_id !== p.market_id ? `market ${code(p.market_id)} -> ${code(a.market_id)}` : ""].filter(Boolean).join("; ") : "";
    return { outcome: p.status, market: code(p.market_id), title: p.title, why_proposed: cut(p.reason, 300), priority: p.priority, adjusted: changes };
  });

  // 4. findings decided: documents, compliance dates, fee terms
  const finding_outcomes: { from: string; market: string; kind: string; title: string; detail: string; decision: string }[] = [];
  const take = (from: string, rows: { market_id: string | null; findings: unknown }[] | null) => {
    for (const r of rows ?? []) for (const f of (r.findings ?? []) as { kind?: string; title?: string; detail?: string; decision?: string | null; official?: { note?: string } }[]) {
      const at = decidedAt(f.decision);
      if (!at || at < since || DELEGATED.test(f.decision ?? "")) continue;   // calls Claude made for Peter are not lessons
      finding_outcomes.push({ from, market: code(r.market_id), kind: f.kind ?? "", title: cut(f.title, 200), detail: cut(f.detail ?? f.official?.note, 300), decision: cut(f.decision, 60) });
    }
  };
  const recent = new Date(Date.parse(since) - 45 * 86400_000).toISOString();   // a finding can be decided weeks after it was raised
  const [{ data: sr }, { data: ov }, { data: fv }] = await Promise.all([
    db.from("source_reviews").select("market_id,findings").gte("created_at", recent).limit(500),
    db.from("obligation_verifications").select("market_id,findings").gte("created_at", recent).limit(200),
    db.from("fee_verifications").select("market_id,findings").gte("created_at", recent).limit(200),
  ]);
  take("SharePoint document", sr); take("compliance-date check", ov); take("fee-terms check", fv);

  // 5. guidance people wrote on single tasks (may generalise)
  const { data: notes } = await db.from("action_guidance").select("action_id,body,created_by,actions(title,market_id,stream)").eq("source", "person")
    .not("created_by", "is", null).gte("created_at", since).limit(40);
  const person_guidance = ((notes ?? []) as unknown as { action_id: string; body: string; created_by: string; actions: { title: string; market_id: string | null; stream: string | null } | null }[])
    .map((n) => ({ task: n.actions?.title, market: code(n.actions?.market_id), stream: n.actions?.stream ?? "", by: who(n.created_by), note: cut(n.body, 600) }));

  // 6. done detection: tasks the Hub closed that a person reopened, and "looks done" calls confirmed or rejected
  const { data: checks } = await db.from("completion_checks").select("status,confidence,evidence,actions(title,market_id)").in("status", ["accepted", "kept", "reopened"])
    .not("decided_by", "is", null).gte("decided_at", since).limit(40);
  const done_outcomes = ((checks ?? []) as unknown as { status: string; confidence: string; evidence: string; actions: { title: string; market_id: string | null } | null }[])
    .map((c) => ({ outcome: c.status === "reopened" ? "Hub closed it, a person REOPENED it" : c.status === "accepted" ? "confirmed done" : "person said NOT done yet",
      task: c.actions?.title, market: code(c.actions?.market_id), hub_evidence: cut(c.evidence, 500), confidence: c.confidence }));

  // 7. task tidy-ups accepted or left alone
  const { data: tidy } = await db.from("hygiene_findings").select("kind,reason,status,actions:action_id(title,market_id)").in("status", ["applied", "dismissed"]).gte("decided_at", since).limit(60);
  const tidy_outcomes = ((tidy ?? []) as unknown as { kind: string; reason: string; status: string; actions: { title: string; market_id: string | null } | null }[])
    .map((t) => ({ outcome: t.status === "applied" ? "accepted" : "left as it was", kind: t.kind, task: t.actions?.title, market: code(t.actions?.market_id), hub_reason: cut(t.reason, 300) }));

  // 8. the Hub's recommendations on decisions: where a person went the other way (the strongest lesson), plus agreement counts
  const { data: ro } = await db.from("rec_outcomes").select("source,market_id,title,rec_action,rec_confidence,rec_reason,decision,agreed").gte("decided_at", since).limit(400);
  const rec_outcomes = {
    agreed: (ro ?? []).filter((r) => r.agreed).length, disagreed: (ro ?? []).filter((r) => !r.agreed).length,
    disagreements: (ro ?? []).filter((r) => !r.agreed).slice(0, 60).map((r) => ({ kind: r.source, market: code(r.market_id), item: cut(r.title, 200),
      hub_said: `${r.rec_action} (${r.rec_confidence}): ${cut(r.rec_reason, 200)}`, person_chose: r.decision })),
  };

  return { plan_rewrites, draft_outcomes, proposal_outcomes, finding_outcomes, person_guidance, done_outcomes, tidy_outcomes, rec_outcomes };
}
export type Signals = Awaited<ReturnType<typeof gatherSignals>>;
export const signalCounts = (s: Signals) => ({ plan_rewrites: s.plan_rewrites.length, drafts: s.draft_outcomes.length, proposals: s.proposal_outcomes.length,
  findings: s.finding_outcomes.length, guidance: s.person_guidance.length, done_checks: s.done_outcomes.length, tidy_ups: s.tidy_outcomes.length,
  recommendations: s.rec_outcomes.agreed + s.rec_outcomes.disagreed });

// ---------------------------------------------------------------- learning
const Lesson = z.object({
  summary: z.string().describe("2-3 sentences: what the team's behaviour shows, in plain English"),
  new_rules: z.array(z.object({
    scope: z.enum(SCOPES),
    market_code: z.string().describe("market code the rule is limited to, or \"\" for every market"),
    stream: z.string().describe("stream code the rule is limited to, or \"\" for every stream"),
    rule: z.string().describe("one short imperative instruction, specific (names, dates, amounts, thresholds)"),
    evidence: z.string().describe("what people did that shows this, briefly"),
  })).describe("at most 8; only new lessons not already covered by an existing rule"),
  reinforce: z.array(z.object({ rule_id: z.string(), evidence: z.string() })).describe("existing rules the new behaviour confirms"),
  retire: z.array(z.object({ rule_id: z.string(), why: z.string() })).describe("existing learned rules the team's behaviour now contradicts"),
  task_notes: z.array(z.object({ action_id: z.string(), note: z.string() })).describe("for a rewritten plan: one note on that task, only when the lesson is specific to it"),
});

export async function runLearning(db: Db, opts: { since?: string } = {}) {
  const { data: last } = await db.from("learning_runs").select("started_at").is("error", null).not("finished_at", "is", null).order("started_at", { ascending: false }).limit(1).maybeSingle();
  // first run looks back 14 days so the loop starts with what the team has already done
  const since = opts.since ?? last?.started_at ?? new Date(Date.now() - 14 * 86400_000).toISOString();
  const { data: run } = await db.from("learning_runs").insert({}).select("id").single();
  const finish = (patch: Record<string, unknown>) => db.from("learning_runs").update({ finished_at: new Date().toISOString(), ...patch }).eq("id", run!.id);
  try {
    const s = await gatherSignals(db, since);
    const counts = signalCounts(s);
    if (!Object.values(counts).some(Boolean)) { await finish({ signals: counts, summary: "Nothing new to learn from." }); return { ...counts, new_rules: 0, reinforced: 0, retired: 0, task_notes: 0 }; }

    const [{ data: rules }, { data: mk }, { data: streams }] = await Promise.all([
      db.from("learned_rules").select("id,scope,rule,signals,source,market_id,stream").eq("status", "active").limit(200),
      db.from("markets").select("id,code,name"), db.from("streams").select("code,name"),
    ]);
    const code = (id: string | null) => mk?.find((m) => m.id === id)?.code ?? "";
    const prompt = `You run the learning loop of the Yo-Chi International Hub, which tracks Yo-Chi's overseas markets (JVs, master franchises), their entities, agreements, tax and statutory compliance, royalties and fees.
An AI agent writes task plans and email drafts, triages email into proposed tasks, and reads documents and official rules into proposed updates. People then accept, adjust, rewrite or reject that work.
Below is what people did since ${since.slice(0, 10)}. Work out what they are teaching the Hub, as rules the agent must follow next time.

Rules of thumb:
- A rewritten plan is a direct correction: compare the two versions and capture what the person changed that will matter again (owners, advisers, sequencing, dates, tone, what to leave out). Single rewrites can make a rule if the lesson is general; otherwise use a task note.
- Dismissals and set-asides are weaker: make a rule only when several share a pattern (e.g. a sender, a kind of email, a kind of finding that is always set aside), and say precisely what to stop proposing.
- Adjustments on approval (owner, due date, market, priority, title) are strong signals for defaults.
- Drafts a person EDITED before using (hub_body vs sent_body) are the strongest signal on writing: capture what they changed (tone, length, greeting, sign-off, who is cc'd, facts added or removed) as drafts rules.
- Discarded drafts: look for what is wrong with them (recipient, tone, length, content). Used drafts confirm the approach.
- A guidance note a person wrote on one task may apply to the whole stream or market; generalise only when it clearly does.
- Never duplicate an existing rule; reinforce it instead. Retire a learned rule only when the behaviour now clearly contradicts it (never retire source=person rules).
- Done checks: a task the Hub closed that a person reopened means the evidence was not enough - write a rule (scope plans) about what does NOT count as done for that kind of task.
- rec_outcomes: the Hub recommended accept / keep on each decision; "disagreements" are where the person went the other way. Each is a direct correction of the Hub's judgement - write rules (scope documents for document findings, email_triage for suggested contacts, compliance for compliance dates, urgent problems and fee terms) that would have made the recommendation right, e.g. what kind of finding this team always sets aside. A high-confidence miss matters most.
- Scopes: plans (task plans and "Do it" work), drafts (email drafts), email_triage (which emails become proposals and how), documents (SharePoint document reviews), compliance (deadline / fee checks), general (everything).
- Each rule: one short imperative sentence, concrete, no hedging. Market codes: ${(mk ?? []).map((m) => `${m.code}=${m.name}`).join("; ")}. Stream codes: ${(streams ?? []).map((x) => `${x.code}=${x.name}`).join("; ")}.
- If nothing worth learning, return empty lists.

EXISTING RULES: ${JSON.stringify((rules ?? []).map((r) => ({ id: r.id, scope: r.scope, market: code(r.market_id), stream: r.stream ?? "", rule: r.rule, signals: r.signals, source: r.source })))}

WHAT PEOPLE DID:
${JSON.stringify(s).slice(0, 150000)}`;
    const msg = await new Anthropic().beta.messages.stream({
      model: "claude-opus-5-5", max_tokens: 16000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
      output_config: { effort: "medium", format: betaZodOutputFormat(Lesson) },
      messages: [{ role: "user", content: prompt }],
    }).finalMessage();
    if (msg.stop_reason === "refusal") throw new Error("model declined");
    const x = Lesson.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));

    const known = new Set((rules ?? []).map((r) => r.id));
    const learned = new Set((rules ?? []).filter((r) => r.source === "learned").map((r) => r.id));
    const marketId = (c: string) => mk?.find((m) => m.code.toUpperCase() === c.trim().toUpperCase())?.id ?? null;
    const streamOk = (c: string) => (streams ?? []).some((x) => x.code === c.trim()) ? c.trim() : null;
    let added = 0, reinforced = 0, retired = 0, notes = 0;
    for (const r of x.new_rules.slice(0, 8)) {
      if (!r.rule.trim()) continue;
      const { error } = await db.from("learned_rules").insert({ scope: r.scope, market_id: r.market_code ? marketId(r.market_code) : null, stream: r.stream ? streamOk(r.stream) : null,
        rule: r.rule.trim(), evidence: cut(r.evidence, 1000) });
      if (!error) added++;
    }
    for (const r of x.reinforce) {
      if (!known.has(r.rule_id)) continue;
      const cur = rules!.find((y) => y.id === r.rule_id)!;
      await db.from("learned_rules").update({ signals: cur.signals + 1, last_seen_at: new Date().toISOString(), updated_at: new Date().toISOString() }).eq("id", r.rule_id);
      reinforced++;
    }
    for (const r of x.retire) {
      if (!learned.has(r.rule_id)) continue;
      await db.from("learned_rules").update({ status: "retired", evidence: cut(`Retired ${new Date().toISOString().slice(0, 10)}: ${r.why}`, 1000), updated_at: new Date().toISOString() }).eq("id", r.rule_id);
      retired++;
    }
    const rewritten = new Set(s.plan_rewrites.map((p) => p.action_id));
    for (const n of x.task_notes) {
      if (!rewritten.has(n.action_id) || !n.note.trim()) continue;
      const { error } = await db.from("action_guidance").insert({ action_id: n.action_id, body: n.note.trim(), source: "learned" });
      if (!error) notes++;
    }
    await finish({ signals: counts, new_rules: added, reinforced, retired, task_notes: notes, summary: x.summary });
    return { ...counts, new_rules: added, reinforced, retired, task_notes: notes };
  } catch (e) {
    await finish({ error: e instanceof Error ? e.message : String(e) });
    throw e;
  }
}

// ---------------------------------------------------------------- is it getting smarter?
// Weekly acceptance of the Hub's output over the last 8 weeks (higher = the team keeps more of what it proposes).
export async function learningTrend(db: Db) {
  const from = new Date(Date.now() - 56 * 86400_000).toISOString();
  const [{ data: props }, { data: drafts }, { data: plans }, { data: sr }, { data: ov }] = await Promise.all([
    db.from("proposals").select("status,decided_at").in("status", ["approved", "dismissed"]).gte("decided_at", from),
    db.from("email_drafts").select("status,decided_at").in("status", ["used", "discarded"]).gte("decided_at", from),
    db.from("action_plans").select("source,created_at").gte("created_at", from),
    selectAll((a, b) => db.from("source_reviews").select("findings").gte("created_at", new Date(Date.now() - 100 * 86400_000).toISOString()).order("id").range(a, b)).then((data) => ({ data })),
    db.from("obligation_verifications").select("findings").gte("created_at", new Date(Date.now() - 100 * 86400_000).toISOString()).limit(300),
  ]);
  const week = (iso: string) => { const d = new Date(iso); d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7)); return d.toISOString().slice(0, 10); };
  const out: Record<string, { proposals: [number, number]; drafts: [number, number]; plans: [number, number]; findings: [number, number] }> = {};
  const slot = (iso: string) => (out[week(iso)] ??= { proposals: [0, 0], drafts: [0, 0], plans: [0, 0], findings: [0, 0] });
  for (const p of props ?? []) { const s = slot(p.decided_at!); s.proposals[1]++; if (p.status === "approved") s.proposals[0]++; }
  for (const d of drafts ?? []) { const s = slot(d.decided_at!); s.drafts[1]++; if (d.status === "used") s.drafts[0]++; }
  // plans kept as written = agent plans not followed by a person's rewrite (approximation: agent vs edited counts)
  for (const p of plans ?? []) { const s = slot(p.created_at); if (p.source === "edited") s.plans[1]++; else { s.plans[0]++; s.plans[1]++; } }
  for (const r of [...(sr ?? []), ...(ov ?? [])]) for (const f of (r.findings ?? []) as { decision?: string | null }[]) {
    const at = decidedAt(f.decision); if (!at || at < from || DELEGATED.test(f.decision ?? "")) continue;
    const s = slot(at); s.findings[1]++; if (/^accept/i.test(f.decision ?? "")) s.findings[0]++;
  }
  return Object.entries(out).sort(([a], [b]) => a.localeCompare(b)).map(([wk, v]) => ({ week: wk, ...v }));
}
