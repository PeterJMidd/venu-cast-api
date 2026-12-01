"use client";

// The task agent on an action: plan it, research it, do it (drafts only -
// nothing is ever emailed), and make it repeat.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe } from "@/lib/hooks";
import { renderMarkdown } from "@/lib/markdown";
import { composeLink, copyDraftBody } from "@/lib/compose";
import type { Action } from "@/lib/types";

type Run = { id: string; mode: string; question: string | null; status: string; output: string | null; error: string | null;
  sources: { kind: string; title: string; url?: string }[]; steps: { tool: string }[]; created_at: string };
export type Draft = { id: string; to_addresses: string | null; cc_addresses: string | null; subject: string; body: string; status: string; created_at: string };
type Routine = { id: string; name: string; instruction: string; cadence: string; next_run_on: string; is_active: boolean };

const LABEL: Record<string, string> = { propose: "Plan", research: "Research", execute: "Done for you", routine: "Routine run" };

export default function AgentPanel({ action }: { action: Action & { recurrence?: string } }) {
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const [question, setQuestion] = useState("");
  const [extra, setExtra] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const { data: runs = [] } = useQuery({
    queryKey: ["agent_runs", action.id],
    queryFn: async () => (await must(sb().from("agent_runs").select("*").eq("action_id", action.id).order("created_at", { ascending: false }).limit(20))) as Run[],
    refetchInterval: (q) => ((q.state.data as Run[] | undefined)?.some((r) => r.status === "running") ? 4000 : false),
  });
  const { data: drafts = [] } = useQuery({
    queryKey: ["email_drafts", action.id],
    queryFn: async () => (await must(sb().from("email_drafts").select("*").eq("action_id", action.id).eq("status", "draft").order("created_at", { ascending: false }))) as Draft[],
    refetchInterval: runs.some((r) => r.status === "running") ? 5000 : false,
  });
  const { data: routines = [] } = useQuery({
    queryKey: ["routines", action.id],
    queryFn: async () => (await must(sb().from("routines").select("*").eq("action_id", action.id).order("created_at"))) as Routine[],
  });

  const running = runs.some((r) => r.status === "running");
  const lastPlan = runs.find((r) => r.mode === "propose" && r.status === "done");
  const suggestedRoutine = useMemo(() => lastPlan?.output?.match(/ROUTINE:\s*([\s\S]+?)(\n#|\n\n|$)/)?.[1]?.trim() ?? "", [lastPlan]);

  async function start(mode: "propose" | "research" | "execute", q?: string) {
    setErr(null);
    setStarting(true);
    const r = await fetch(`/api/actions/${action.id}/agent`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode, question: q }),
    });
    const j = await r.json().catch(() => ({}));
    setStarting(false);
    if (!r.ok) return setErr(j.error ?? `Error ${r.status}`);
    if (mode === "research") setQuestion("");
    if (mode === "execute") setExtra("");
    await invalidate("agent_runs");
  }

  return (
    <div className="space-y-3 rounded-xl border border-brand-100 bg-brand-50/40 p-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-bold text-brand-700">Task agent</h3>
        {running && <span className="animate-pulse text-xs text-brand-700">Working… (usually 1–4 minutes)</span>}
      </div>
      <p className="text-[11px] text-gray-500">
        Uses the Hub, SharePoint, the Yo-Chi data lake and the web. It never sends email — it prepares drafts for you to open in Outlook.
      </p>

      <div className="flex flex-wrap gap-2">
        <button disabled={running || starting} onClick={() => start("propose")} className="btn-primary">
          {lastPlan ? "Re-plan" : "How do we get this done?"}
        </button>
        {canEdit && (
          <button disabled={running || starting || !lastPlan} onClick={() => start("execute", extra || undefined)} className="btn-ghost"
            title={lastPlan ? "Prepare drafts, attach documents, create follow-ups" : "Make a plan first"}>
            Do it
          </button>
        )}
      </div>
      {canEdit && lastPlan && (
        <input value={extra} onChange={(e) => setExtra(e.target.value)} placeholder="Optional steer for 'Do it', e.g. draft the email to Blue Rock only" className="input text-xs" />
      )}
      <div className="flex gap-2">
        <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask the agent to research something about this action…" className="input text-xs" />
        <button disabled={running || starting || !question.trim()} onClick={() => start("research", question.trim())} className="btn-ghost">Research</button>
      </div>
      {err && <p className="text-xs text-red-600">{err}</p>}

      {canEdit && <Repeat action={action} suggested={suggestedRoutine} routines={routines} />}

      {drafts.length > 0 && (
        <div>
          <div className="label">Email drafts (not sent)</div>
          <ul className="space-y-2">{drafts.map((d) => <DraftCard key={d.id} d={d} canEdit={canEdit} />)}</ul>
        </div>
      )}

      <div className="space-y-2">
        {runs.map((r) => <RunCard key={r.id} r={r} />)}
      </div>
    </div>
  );
}

function RunCard({ r }: { r: Run }) {
  const [open, setOpen] = useState(r.mode !== "routine");
  return (
    <div className="rounded-lg border border-gray-200 bg-white p-2">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 text-left text-xs">
        <span className="font-semibold">{LABEL[r.mode] ?? r.mode}</span>
        <span className="text-gray-400">{new Date(r.created_at).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}</span>
        {r.status === "running" && <span className="text-brand-600">working…</span>}
        {r.status === "queued" && <span className="text-gray-500">queued (bulk run)</span>}
        {r.status === "failed" && <span className="text-red-600">failed</span>}
        {r.steps?.length > 0 && <span className="text-gray-400">· {r.steps.length} lookups</span>}
        <span className="ml-auto text-gray-400">{open ? "▾" : "▸"}</span>
      </button>
      {r.question && <div className="mt-1 text-xs italic text-gray-500">{r.question}</div>}
      {open && r.output && <div className="prose-hub mt-2" dangerouslySetInnerHTML={{ __html: renderMarkdown(r.output) }} />}
      {open && r.error && <p className="mt-1 text-xs text-red-600">{r.error}</p>}
      {open && r.sources?.length > 0 && (
        <ul className="mt-2 flex flex-wrap gap-1">
          {r.sources.map((s, i) => (
            <li key={i} className="max-w-[16rem] truncate rounded bg-gray-100 px-1.5 py-0.5 text-[10px] text-gray-600">
              {s.kind === "sharepoint" ? "📄 " : "🌐 "}
              {s.url && /^https?:\/\//.test(s.url) ? <a href={s.url} target="_blank" rel="noreferrer" className="underline">{s.title}</a> : s.title}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function DraftCard({ d, canEdit }: { d: Draft; canEdit: boolean }) {
  const invalidate = useInvalidate();
  const [show, setShow] = useState(false);
  // Outlook on the web opens a NEW pre-filled message; the person sends it.
  // A long body is left out of the link (Microsoft sign-in rejects long links) and copied to the clipboard instead.
  const compose = composeLink(d);
  async function mark(status: "used" | "discarded") {
    await must(sb().from("email_drafts").update({ status }).eq("id", d.id));
    invalidate("email_drafts");
  }
  return (
    <li className="rounded-lg border border-amber-200 bg-amber-50 p-2 text-xs">
      <div className="font-semibold">{d.subject}</div>
      <div className="text-gray-500">To: {d.to_addresses || "(add recipient)"}{d.cc_addresses ? ` · Cc: ${d.cc_addresses}` : ""}</div>
      {show && <pre className="mt-1 whitespace-pre-wrap font-sans text-gray-800">{d.body}</pre>}
      <div className="mt-1 flex flex-wrap gap-2">
        <button onClick={() => setShow(!show)} className="text-brand-700 underline">{show ? "Hide" : "Read"}</button>
        <a href={compose.url} target="_blank" rel="noreferrer" onClick={() => { copyDraftBody(d); if (canEdit) mark("used"); }} className="text-brand-700 underline">Open in Outlook</a>
        {compose.pasted && <span className="text-gray-500">(long draft: text copied - paste it in)</span>}
        <button onClick={() => navigator.clipboard.writeText(`Subject: ${d.subject}\n\n${d.body}`)} className="text-brand-700 underline">Copy</button>
        {canEdit && <button onClick={() => mark("discarded")} className="text-gray-400 underline">Discard</button>}
      </div>
    </li>
  );
}

function Repeat({ action, suggested, routines }: { action: Action & { recurrence?: string }; suggested: string; routines: Routine[] }) {
  const invalidate = useInvalidate();
  const { data: me } = useMe();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(action.title);
  const [instruction, setInstruction] = useState(suggested);
  const [cadence, setCadence] = useState("monthly");
  async function setRecurrence(v: string) {
    await must(sb().from("actions").update({ recurrence: v }).eq("id", action.id));
    invalidate("action", "actions");
  }
  async function addRoutine() {
    await must(sb().from("routines").insert({ action_id: action.id, name, instruction, cadence, created_by: me?.id }));
    setOpen(false);
    invalidate("routines");
  }
  async function toggle(r: Routine) {
    await must(sb().from("routines").update({ is_active: !r.is_active }).eq("id", r.id));
    invalidate("routines");
  }
  return (
    <div className="rounded-lg bg-white p-2 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">Repeat this action:</span>
        <select value={action.recurrence ?? "none"} onChange={(e) => setRecurrence(e.target.value)} className="input w-auto py-1 text-xs">
          <option value="none">Does not repeat</option><option value="weekly">Weekly</option><option value="monthly">Monthly</option>
          <option value="quarterly">Quarterly</option><option value="annual">Annually</option>
        </select>
        <button onClick={() => { setOpen(!open); if (!instruction) setInstruction(suggested); }} className="text-brand-700 underline">
          {open ? "Close" : "Add an automatic routine"}
        </button>
      </div>
      {routines.map((r) => (
        <div key={r.id} className="mt-1 flex items-center gap-2 text-gray-600">
          <span className={r.is_active ? "" : "line-through"}>{r.name} · {r.cadence} · next {r.next_run_on}</span>
          <button onClick={() => toggle(r)} className="text-brand-700 underline">{r.is_active ? "Pause" : "Resume"}</button>
        </div>
      ))}
      {open && (
        <div className="mt-2 space-y-2">
          <input value={name} onChange={(e) => setName(e.target.value)} className="input py-1 text-xs" placeholder="Routine name" />
          <textarea rows={3} value={instruction} onChange={(e) => setInstruction(e.target.value)} className="input text-xs"
            placeholder="What should the agent check each time? e.g. Confirm the Singapore royalty for last month was invoiced and received; list any gap." />
          <div className="flex items-center gap-2">
            <select value={cadence} onChange={(e) => setCadence(e.target.value)} className="input w-auto py-1 text-xs">
              <option value="daily">Daily</option><option value="weekly">Weekly</option><option value="monthly">Monthly</option><option value="quarterly">Quarterly</option>
            </select>
            <button disabled={!instruction.trim()} onClick={addRoutine} className="btn-primary">Save routine</button>
          </div>
          <p className="text-gray-400">Each run posts its result as an update on this action (the owner is notified).</p>
        </div>
      )}
    </div>
  );
}
