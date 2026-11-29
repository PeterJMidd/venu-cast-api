"use client";

// Execution: one box per outstanding task with its plan laid out as
// what's needed / research / draft emails / delegation / lodgement and completion,
// and the controls to do each part. Everything done here updates the task.
// Work through them in a list, or one by one.
import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useActions, useInvalidate, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { dueState, fmtDate } from "@/lib/format";
import { renderMarkdown } from "@/lib/markdown";
import type { Action } from "@/lib/types";
import { DraftCard } from "@/components/AgentPanel";
import BulkRun from "@/components/BulkRun";
import { GuidanceNotes, PlanVersions, type Plan } from "@/components/PlanGuidance";
import { Empty } from "@/components/ui";
import { selectAll } from "@/lib/pages";

type Run = { id: string; action_id: string; mode: string; status: string; output: string | null; question: string | null; created_at: string };
type Draft = { id: string; action_id: string; to_addresses: string | null; cc_addresses: string | null; subject: string; body: string; status: string; created_at: string };

// split the plan into its "## " sections
function sections(md: string | null | undefined) {
  const out: Record<string, string> = {};
  if (!md) return out;
  for (const part of md.split(/\n(?=## )/)) {
    const m = part.match(/^## (.+)\n([\s\S]*)$/);
    if (m) out[m[1].trim().toLowerCase()] = m[2].trim();
  }
  return out;
}
const pick = (s: Record<string, string>, ...keys: string[]) => keys.map((k) => s[k] ? (keys.length > 1 ? `**${k[0].toUpperCase()}${k.slice(1)}**\n\n${s[k]}` : s[k]) : "").filter(Boolean).join("\n\n");

export default function ExecutePage() {
  const { data: me } = useMe();
  const { data: actions = [], isLoading } = useActions({ openOnly: true });
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const [owner, setOwner] = useState("me");
  const [market, setMarket] = useState("");
  const [due, setDue] = useState("");
  const [onlyNoPlan, setOnlyNoPlan] = useState(false);
  const [mode, setMode] = useState<"list" | "one">("list");
  const [idx, setIdx] = useState(0);
  const [openId, setOpenId] = useState<string | null>(null);

  const { data: runs = [] } = useQuery({
    queryKey: ["agent_runs", "execution"],
    queryFn: async () => (await selectAll((a, b) => sb().from("agent_runs").select("id,action_id,mode,status,output,question,created_at")
      .in("mode", ["propose", "execute", "research"]).order("created_at", { ascending: false }).order("id").range(a, b))) as Run[],
    refetchInterval: (q) => ((q.state.data as Run[] | undefined)?.some((r) => r.status === "running" || r.status === "queued") ? 8000 : false),
  });
  const { data: drafts = [] } = useQuery({
    queryKey: ["email_drafts", "execution"],
    queryFn: async () => (await selectAll((a, b) => sb().from("email_drafts").select("*").eq("status", "draft").order("created_at", { ascending: false }).order("id").range(a, b))) as Draft[],
    refetchInterval: runs.some((r) => r.status === "running") ? 8000 : false,
  });

  const { data: plans = [] } = useQuery({
    queryKey: ["action_plans", "execution"],
    queryFn: async () => (await selectAll((a, b) => sb().from("action_plans").select("*").order("updated_at", { ascending: false }).order("id").range(a, b))) as Plan[],
    refetchInterval: runs.some((r) => r.mode === "propose" && (r.status === "running" || r.status === "queued")) ? 8000 : false,
  });
  const planOf = (id: string) => plans.find((p) => p.action_id === id);
  const busyOf = (id: string) => runs.find((r) => r.action_id === id && (r.status === "running" || r.status === "queued"));
  const list = useMemo(() => actions.filter((a) => {
    if (owner === "me" ? a.assignee_id !== me?.id : owner && a.assignee_id !== owner) return false;
    if (market && a.market_id !== market) return false;
    if (due && dueState(a) !== due) return false;
    if (onlyNoPlan && planOf(a.id)) return false;
    return true;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [actions, owner, market, due, onlyNoPlan, me, plans]);
  const withPlan = list.filter((a) => planOf(a.id)).length;
  const draftsWaiting = drafts.filter((d) => list.some((a) => a.id === d.action_id)).length;
  const current = list[Math.min(idx, Math.max(0, list.length - 1))];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Execution</h1>
          <p className="max-w-3xl text-sm text-gray-500">Each outstanding task with its plan: what&rsquo;s needed, information and research, draft emails, delegation, and lodgement and completion. Draft plans for them all, then work through them in the list or one by one. Everything you do here is recorded on the task; emails are only ever drafts.</p>
        </div>
        <div className="flex items-start gap-3">
          {me?.role === "admin" && <BulkRun mode="propose" actionIds={list.filter((a) => !planOf(a.id)).map((a) => a.id)} />}
        </div>
      </div>

      <div className="card flex flex-wrap items-center gap-2 p-3 text-sm">
        <select value={owner} onChange={(e) => { setOwner(e.target.value); setIdx(0); }} className="input w-auto">
          <option value="me">My tasks</option><option value="">Everyone</option>
          {people.map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
        </select>
        <select value={market} onChange={(e) => { setMarket(e.target.value); setIdx(0); }} className="input w-auto">
          <option value="">All markets</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
        <select value={due} onChange={(e) => { setDue(e.target.value); setIdx(0); }} className="input w-auto">
          <option value="">Any due date</option><option value="overdue">Overdue</option><option value="soon">Next 14 days</option><option value="later">Later</option><option value="none">No date</option>
        </select>
        <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={onlyNoPlan} onChange={(e) => setOnlyNoPlan(e.target.checked)} /> Without a plan</label>
        <span className="text-xs text-gray-500">{list.length} tasks · {withPlan} with a plan · {draftsWaiting} draft emails waiting</span>
        <span className="ml-auto flex gap-1">
          <button onClick={() => setMode("list")} className={mode === "list" ? "btn-primary py-1 text-xs" : "btn-ghost py-1 text-xs"}>List</button>
          <button onClick={() => setMode("one")} className={mode === "one" ? "btn-primary py-1 text-xs" : "btn-ghost py-1 text-xs"}>One by one</button>
        </span>
      </div>

      {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : list.length === 0 ? <Empty>No outstanding tasks in this view.</Empty>
        : mode === "one" && current ? (
          <div>
            <div className="mb-2 flex items-center justify-between text-sm">
              <button onClick={() => setIdx(Math.max(0, idx - 1))} disabled={idx === 0} className="btn-ghost py-1">← Previous</button>
              <span className="text-gray-500">Task {Math.min(idx, list.length - 1) + 1} of {list.length}</span>
              <button onClick={() => setIdx(Math.min(list.length - 1, idx + 1))} disabled={idx >= list.length - 1} className="btn-ghost py-1">Next →</button>
            </div>
            <TaskBox key={current.id} a={current} plan={planOf(current.id)} busy={busyOf(current.id)} runs={runs.filter((r) => r.action_id === current.id)}
              drafts={drafts.filter((d) => d.action_id === current.id)} open onNext={() => setIdx(Math.min(list.length - 1, idx + 1))} />
          </div>
        ) : (
          <div className="space-y-2">{list.map((a) => (
            <TaskBox key={a.id} a={a} plan={planOf(a.id)} busy={busyOf(a.id)} runs={runs.filter((r) => r.action_id === a.id)}
              drafts={drafts.filter((d) => d.action_id === a.id)} open={openId === a.id} onToggle={() => setOpenId(openId === a.id ? null : a.id)} />
          ))}</div>
        )}
    </div>
  );
}

function Box({ title, md, hasPlan, children }: { title: string; md?: string; hasPlan: boolean; children?: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-gray-200 p-3">
      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{title}</div>
      {md ? <div className="prose prose-sm max-w-none text-sm" dangerouslySetInnerHTML={{ __html: renderMarkdown(md) }} />
        : <p className="text-xs text-gray-400">{hasPlan ? "Nothing in the plan for this." : "Draft the plan to fill this in."}</p>}
      {children}
    </div>
  );
}

function TaskBox({ a, plan, busy, runs, drafts, open, onToggle, onNext }:
  { a: Action; plan?: Plan; busy?: Run; runs: Run[]; drafts: Draft[]; open: boolean; onToggle?: () => void; onNext?: () => void }) {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const [err, setErr] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [evidence, setEvidence] = useState("");
  const [note, setNote] = useState("");
  const s = sections(plan?.body);
  const lastDone = runs.find((r) => r.mode === "execute" && r.status === "done");
  const answers = runs.filter((r) => r.mode === "research" && r.status === "done").slice(0, 3);
  const owner = people.find((p) => p.id === a.assignee_id)?.full_name ?? a.assignee_text ?? "Unassigned";
  const late = dueState(a) === "overdue";

  async function agent(mode: "propose" | "execute" | "research", question?: string) {
    setErr(null);
    const r = await fetch(`/api/actions/${a.id}/agent`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode, question }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("agent_runs");
  }
  async function comment(body: string) {
    await sb().from("comments").insert({ action_id: a.id, author_id: me?.id, body });
  }
  async function setOwner(id: string) {
    const who = people.find((p) => p.id === id);
    await must(sb().from("actions").update({ assignee_id: id || null, assignee_text: null }).eq("id", a.id));
    await comment(`Delegated to ${who?.full_name ?? who?.email ?? "nobody"} from the Execution page.`);
    invalidate("actions", "comments");
  }
  async function setStatus(status: "in_progress" | "waiting" | "done") {
    setErr(null);
    try {
      if (evidence) {
        if (!/^https:\/\//i.test(evidence)) throw new Error("Evidence links must start with https://");
        const doc = await must(sb().from("documents").insert({ title: `${a.title} — evidence`, market_id: a.market_id, doc_type: "filing", version_status: "final",
          kind: "link", url: evidence, doc_date: new Date().toISOString().slice(0, 10) }).select("id").single()) as { id: string };
        await sb().from("document_links").insert({ document_id: doc.id, action_id: a.id });
      }
      await must(sb().from("actions").update({ status }).eq("id", a.id));
      const label = { in_progress: "Started", waiting: "Waiting on someone", done: "Completed" }[status];
      await comment(`**${label}** (Execution page).${note ? `\n\n${note}` : ""}${evidence ? `\n\nEvidence: ${evidence}` : ""}`);
      setNote(""); setEvidence("");
      invalidate("actions", "comments", "docs");
      if (status === "done" && onNext) onNext();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div className={`card ${open ? "p-4" : "p-3"}`}>
      <div className="flex flex-wrap items-center gap-2">
        <button onClick={onToggle} className="flex-1 text-left">
          <div className="font-semibold">{a.title}</div>
          <div className="text-xs text-gray-500">
            {markets.find((m) => m.id === a.market_id)?.code ?? "Group"} · {owner} · <span className={late ? "font-semibold text-red-600" : ""}>due {fmtDate(a.due_date)}</span>
            {a.requested_by ? ` · asked by ${a.requested_by}` : ""} · {a.status.replace("_", " ")}
          </div>
        </button>
        <span className="text-[11px]">
          {busy ? <span className="animate-pulse text-brand-700">{busy.status === "queued" ? "queued" : busy.mode === "propose" ? "drafting plan…" : "working…"}</span>
            : plan ? <span className="text-emerald-700">✓ plan</span> : <span className="text-gray-400">no plan</span>}
          {drafts.length > 0 && <span className="ml-2 text-amber-700">✉ {drafts.length} draft{drafts.length > 1 ? "s" : ""}</span>}
        </span>
        {canEdit && !busy && <button onClick={() => agent("propose")} className="btn-ghost py-1 text-xs">{plan ? "Redo plan" : "Draft plan"}</button>}
        {canEdit && !busy && <button onClick={() => agent("execute")} className="btn-primary py-1 text-xs">Do it</button>}
        <Link href={`?action=${a.id}`} scroll={false} className="text-xs text-brand-700 underline">Open task</Link>
      </div>
      {err && <p className="mt-1 text-xs text-red-600">{err}</p>}

      {open && (
        <div className="mt-3 grid gap-3 lg:grid-cols-2">
          <div className="space-y-2 lg:col-span-2">
            <GuidanceNotes actionId={a.id} canEdit={canEdit} busy={!!busy} onRedo={() => agent("propose")} />
            <PlanVersions actionId={a.id} latest={plan} canEdit={canEdit} />
          </div>
          <Box hasPlan={!!plan} title="1. What's needed" md={pick(s, "what this needs", "how to get it done") || a.description || undefined} />
          <Box hasPlan={!!plan} title="2. Information and research" md={pick(s, "what we already know", "research", "documents found") || undefined}>
            {answers.map((r) => (
              <details key={r.id} className="mt-2 text-xs"><summary className="cursor-pointer text-brand-700">Q: {r.question}</summary>
                <div className="prose prose-sm mt-1 max-w-none" dangerouslySetInnerHTML={{ __html: renderMarkdown(r.output ?? "") }} /></details>
            ))}
            {canEdit && <form className="mt-2 flex gap-1" onSubmit={(e) => { e.preventDefault(); if (q.trim()) { agent("research", q.trim()); setQ(""); } }}>
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask the agent a question about this task…" className="input flex-1 py-1 text-xs" />
              <button className="btn-ghost py-1 text-xs">Ask</button>
            </form>}
          </Box>
          <Box hasPlan={!!plan} title="3. Draft emails" md={drafts.length ? undefined : s["drafts i can prepare"]}>
            {drafts.length > 0 && <ul className="space-y-2">{drafts.map((d) => <DraftCard key={d.id} d={d} canEdit={canEdit} />)}</ul>}
            {canEdit && !busy && <button onClick={() => agent("execute", "Prepare only the email drafts this task needs (to the right people, with the facts and attachments named). Do not create follow-up actions.")}
              className="mt-2 text-xs text-brand-700 underline">{drafts.length ? "Draft more emails" : "Draft the emails"}</button>}
            <p className="mt-1 text-[10px] text-gray-400">Drafts open in Outlook for you to check and send. The Hub never sends them.</p>
          </Box>
          <Box hasPlan={!!plan} title="4. Delegation" md={pick(s, "delegation", "who to involve") || undefined}>
            {canEdit && <div className="mt-2 flex items-center gap-2 text-xs">
              <span className="text-gray-500">Owner</span>
              <select value={a.assignee_id ?? ""} onChange={(e) => setOwner(e.target.value)} className="input w-auto py-1 text-xs">
                <option value="">Unassigned</option>{people.map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
              </select>
            </div>}
          </Box>
          <div className="lg:col-span-2">
            <Box hasPlan={!!plan} title="5. Lodgement, execution and completion" md={pick(s, "lodgement and completion", "risks and open questions") || undefined}>
              {lastDone && <details className="mt-2 text-xs"><summary className="cursor-pointer text-brand-700">What the agent has done ({new Date(lastDone.created_at).toLocaleDateString("en-AU")})</summary>
                <div className="prose prose-sm mt-1 max-w-none" dangerouslySetInnerHTML={{ __html: renderMarkdown(lastDone.output ?? "") }} /></details>}
              {canEdit && <div className="mt-3 grid gap-2 md:grid-cols-3">
                <input value={evidence} onChange={(e) => setEvidence(e.target.value)} placeholder="Evidence link (lodgement receipt, signed copy…)" className="input py-1 text-xs" />
                <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Note for the task (what was done)" className="input py-1 text-xs md:col-span-2" />
                <div className="flex flex-wrap gap-1 md:col-span-3">
                  <button onClick={() => setStatus("in_progress")} className="btn-ghost py-1 text-xs">Started</button>
                  <button onClick={() => setStatus("waiting")} className="btn-ghost py-1 text-xs">Waiting on someone</button>
                  <button onClick={() => setStatus("done")} className="btn-primary py-1 text-xs">Completed{onNext ? " → next" : ""}</button>
                </div>
              </div>}
            </Box>
          </div>
        </div>
      )}
    </div>
  );
}
