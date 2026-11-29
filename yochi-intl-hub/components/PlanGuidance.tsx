"use client";

// A task's plan (every version kept: the agent's and each edit) and the team's
// guidance notes. Both save continuously while you type; nothing is overwritten.
// The agent reads the latest plan and every guidance note on each run, and
// guidance from similar tasks, so the learning builds up.
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe, useProfiles } from "@/lib/hooks";
import { renderMarkdown } from "@/lib/markdown";

export type Plan = { id: string; action_id: string; body: string; source: "agent" | "edited" | "placeholder"; created_by: string | null; created_at: string; updated_at: string };
type Note = { id: string; body: string; created_by: string | null; created_at: string; updated_at: string };

const when = (d: string) => new Date(d).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });

// save `value` 1.2s after typing stops (and when the box loses focus)
function useAutosave(value: string, save: (v: string) => Promise<void>, enabled: boolean) {
  const [state, setState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const last = useRef(value);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const flush = async () => {
    if (!enabled || value === last.current) return;
    setState("saving");
    try { await save(value); last.current = value; setState("saved"); } catch { setState("error"); }
  };
  useEffect(() => {
    if (!enabled || value === last.current) return;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(flush, 1200);
    return () => { if (timer.current) clearTimeout(timer.current); };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, enabled]);
  return { state, flush, reset: (v: string) => { last.current = v; setState("idle"); } };
}

const Saved = ({ state }: { state: string }) => (
  <span className={`text-[10px] ${state === "error" ? "text-red-600" : "text-gray-400"}`}>
    {state === "saving" ? "Saving…" : state === "saved" ? "✓ Saved" : state === "error" ? "Not saved - check your connection" : ""}
  </span>
);

export function GuidanceNotes({ actionId, canEdit, onRedo, busy }: { actionId: string; canEdit: boolean; onRedo: () => void; busy: boolean }) {
  const { data: me } = useMe();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const { data: notes = [] } = useQuery({
    queryKey: ["action_guidance", actionId],
    queryFn: async () => (await must(sb().from("action_guidance").select("*").eq("action_id", actionId).order("created_at"))) as Note[],
  });
  const [text, setText] = useState("");
  const noteId = useRef<string | null>(null);
  const auto = useAutosave(text, async (v) => {
    if (!v.trim()) return;
    if (noteId.current) await must(sb().from("action_guidance").update({ body: v, updated_at: new Date().toISOString() }).eq("id", noteId.current));
    else noteId.current = ((await must(sb().from("action_guidance").insert({ action_id: actionId, body: v, created_by: me?.id }).select("id").single())) as { id: string }).id;
    invalidate("action_guidance");
  }, canEdit);
  const others = notes.filter((n) => n.id !== noteId.current);

  return (
    <div className="rounded-lg border border-brand-200 bg-brand-50/40 p-3">
      <div className="mb-1 flex items-center justify-between">
        <div className="text-xs font-semibold uppercase tracking-wide text-brand-800">Your guidance <span className="font-normal normal-case text-gray-500">— the agent follows this on every plan and Do it, and on similar tasks</span></div>
        <Saved state={auto.state} />
      </div>
      {others.length > 0 && <ul className="mb-2 space-y-1 text-xs">{others.map((n) => (
        <li key={n.id} className="rounded bg-white px-2 py-1"><span className="text-gray-400">{when(n.updated_at)} · {(n as Note & { source?: string }).source === "learned" ? "learned by the Hub from how this plan was corrected" : people.find((p) => p.id === n.created_by)?.full_name ?? ""}</span><div className="whitespace-pre-wrap">{n.body}</div></li>
      ))}</ul>}
      {canEdit && <>
        <textarea value={text} onChange={(e) => setText(e.target.value)} onBlur={auto.flush} rows={3}
          placeholder="Tweak or steer the task, e.g. 'Use Aprio, not bdc law, for the 8822-B'; 'Janine wants this before the board on 3 Dec'; 'Cc Hollie on anything tax'…"
          className="input w-full text-xs" />
        <div className="mt-1 flex flex-wrap items-center gap-2">
          {text.trim() && <button onClick={async () => { await auto.flush(); noteId.current = null; setText(""); auto.reset(""); }} className="btn-ghost py-0.5 text-[11px]">Start another note</button>}
          <button onClick={async () => { await auto.flush(); onRedo(); }} disabled={busy} className="btn-primary py-0.5 text-[11px]">Redo the plan with this guidance</button>
          <span className="text-[10px] text-gray-500">Notes save as you type and are kept on the task permanently.</span>
        </div>
      </>}
    </div>
  );
}

export function PlanVersions({ actionId, latest, canEdit }: { actionId: string; latest: Plan | undefined; canEdit: boolean }) {
  const { data: me } = useMe();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const { data: versions = [] } = useQuery({
    queryKey: ["action_plans", actionId],
    queryFn: async () => (await must(sb().from("action_plans").select("*").eq("action_id", actionId).order("updated_at", { ascending: false }))) as Plan[],
  });
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState("");
  const [view, setView] = useState<string | null>(null);
  const versionId = useRef<string | null>(null);
  const auto = useAutosave(text, async (v) => {
    if (!v.trim()) return;
    if (versionId.current) await must(sb().from("action_plans").update({ body: v, updated_at: new Date().toISOString() }).eq("id", versionId.current));
    else versionId.current = ((await must(sb().from("action_plans").insert({ action_id: actionId, body: v, source: "edited", created_by: me?.id }).select("id").single())) as { id: string }).id;
    invalidate("action_plans");
  }, canEdit && editing);
  const shown = versions.find((v) => v.id === view);

  return (
    <div className="flex flex-wrap items-center gap-2 text-[11px] text-gray-500">
      {latest && <span>Plan version {versions.length || 1}: {latest.source === "edited" ? `edited by ${people.find((p) => p.id === latest.created_by)?.full_name ?? "the team"}` : latest.source === "placeholder" ? "placeholder, drafted outside the Hub for review" : "drafted by the agent"}, {when(latest.updated_at)}</span>}
      {canEdit && latest && !editing && <button onClick={() => { setText(latest.body); auto.reset(latest.body); versionId.current = null; setEditing(true); }} className="text-brand-700 underline">Edit the plan</button>}
      {versions.length > 1 && (
        <select value={view ?? ""} onChange={(e) => setView(e.target.value || null)} className="input w-auto py-0 text-[11px]">
          <option value="">Earlier versions ({versions.length - 1})</option>
          {versions.slice(1).map((v, i) => <option key={v.id} value={v.id}>v{versions.length - 1 - i} · {v.source} · {when(v.updated_at)}</option>)}
        </select>
      )}
      {editing && (
        <div className="mt-2 w-full">
          <div className="mb-1 flex items-center justify-between"><span className="font-semibold text-gray-700">Editing the plan: saves as a new version as you type; the agent follows your version.</span><Saved state={auto.state} /></div>
          <textarea value={text} onChange={(e) => setText(e.target.value)} onBlur={auto.flush} rows={18} className="input w-full font-mono text-xs" />
          <button onClick={async () => { await auto.flush(); setEditing(false); invalidate("action_plans"); }} className="btn-primary mt-1 py-0.5 text-[11px]">Done editing</button>
        </div>
      )}
      {shown && (
        <div className="mt-2 w-full rounded border border-gray-200 bg-white p-2">
          <div className="mb-1 flex justify-between"><b>Version from {when(shown.updated_at)}</b><button onClick={() => setView(null)} className="underline">Close</button></div>
          <div className="prose prose-sm max-w-none text-gray-800" dangerouslySetInnerHTML={{ __html: renderMarkdown(shown.body) }} />
        </div>
      )}
    </div>
  );
}
