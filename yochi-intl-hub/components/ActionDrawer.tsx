"use client";

// Side panel for one action: edit status/owner/date, read the trail, comment.
// Opened from anywhere with ?action=<id>.
import { useEffect, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import MentionBox from "./MentionBox";
import { must, useComments, useInvalidate, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { STREAMS, fmtDate } from "@/lib/format";
import type { Action } from "@/lib/types";
import { Pill } from "./ui";
import AgentPanel from "./AgentPanel";
import DoneBanner from "./DoneBanner";

export default function ActionDrawer() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const id = params.get("action");
  const close = () => {
    const p = new URLSearchParams(params.toString());
    p.delete("action");
    router.replace(`${pathname}${p.size ? `?${p}` : ""}`, { scroll: false });
  };
  const { data: action } = useQuery({
    queryKey: ["action", id],
    enabled: !!id,
    queryFn: async () => (await must(sb().from("actions").select("*").eq("id", id!).single())) as Action,
  });
  if (!id) return null;
  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-black/30" onClick={close}>
      <div className="h-full w-full max-w-xl overflow-y-auto bg-white p-5 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex justify-end">
          <button onClick={close} className="text-gray-400 hover:text-gray-700" aria-label="Close">✕</button>
        </div>
        {action ? <Editor key={action.id + action.updated_at} action={action} /> : <p className="text-sm text-gray-400">Loading…</p>}
      </div>
    </div>
  );
}

function Editor({ action }: { action: Action }) {
  const { data: me } = useMe();
  const { data: people = [] } = useProfiles();
  const { data: markets = [] } = useMarkets();
  const { data: comments = [] } = useComments(action.id);
  const invalidate = useInvalidate();
  const [a, setA] = useState(action);
  const [err, setErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const canEdit = me?.role === "admin" || me?.role === "member";
  const dirty = JSON.stringify(a) !== JSON.stringify(action);
  useEffect(() => setA(action), [action]);

  async function save() {
    setSaving(true);
    setErr(null);
    try {
      await must(sb().from("actions").update({
        title: a.title, description: a.description, status: a.status, priority: a.priority,
        assignee_id: a.assignee_id, assignee_text: a.assignee_text, due_date: a.due_date,
        market_id: a.market_id, stream: a.stream, requested_by: a.requested_by,
      }).eq("id", a.id));
      await invalidate("actions", "action");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }


  const set = <K extends keyof Action>(k: K, v: Action[K]) => setA({ ...a, [k]: v });
  const who = (id: string | null, text: string | null) =>
    people.find((p) => p.id === id)?.full_name ?? people.find((p) => p.id === id)?.email ?? text ?? "Unknown";

  return (
    <div className="space-y-4">
      <input disabled={!canEdit} value={a.title} onChange={(e) => set("title", e.target.value)}
        className="w-full border-0 text-lg font-bold focus:outline-none" />
      <div className="flex flex-wrap items-center gap-2 text-xs text-gray-500">
        <Pill status={a.status} />
        <span>Source: {a.source}</span>
        {a.asana_url && <a href={a.asana_url} target="_blank" rel="noreferrer" className="text-brand-600 underline">Open in Asana</a>}
        {a.source_ref?.startsWith("http") && <a href={a.source_ref} target="_blank" rel="noreferrer" className="text-brand-600 underline">Source email</a>}
        {a.asana_gid && <span>{a.sync_dirty ? "Waiting to sync to Asana" : `Synced ${fmtDate(a.last_synced_at)}`}</span>}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <label><span className="label">Status</span>
          <select disabled={!canEdit} value={a.status} onChange={(e) => set("status", e.target.value as Action["status"])} className="input">
            <option value="open">Open</option><option value="in_progress">In progress</option>
            <option value="waiting">Waiting on someone</option><option value="done">Done</option><option value="cancelled">Cancelled</option>
          </select></label>
        <label><span className="label">Priority</span>
          <select disabled={!canEdit} value={a.priority} onChange={(e) => set("priority", e.target.value as Action["priority"])} className="input">
            <option value="low">Low</option><option value="normal">Normal</option><option value="high">High</option><option value="urgent">Urgent</option>
          </select></label>
        <label><span className="label">Owner</span>
          <select disabled={!canEdit} value={a.assignee_id ?? ""} onChange={(e) => set("assignee_id", e.target.value || null)} className="input">
            <option value="">— Not a Hub user —</option>
            {people.filter((p) => p.is_active).map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
          </select></label>
        <label><span className="label">Or external owner</span>
          <input disabled={!canEdit} value={a.assignee_text ?? ""} onChange={(e) => set("assignee_text", e.target.value || null)}
            placeholder="e.g. Blue Rock" className="input" /></label>
        <label><span className="label">Due</span>
          <input disabled={!canEdit} type="date" value={a.due_date ?? ""} onChange={(e) => set("due_date", e.target.value || null)} className="input" /></label>
        <label><span className="label">Requested by</span>
          <input disabled={!canEdit} value={a.requested_by ?? ""} onChange={(e) => set("requested_by", e.target.value || null)} className="input" /></label>
        <label><span className="label">Market</span>
          <select disabled={!canEdit} value={a.market_id ?? ""} onChange={(e) => set("market_id", e.target.value || null)} className="input">
            <option value="">Group-wide</option>
            {markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select></label>
        <label><span className="label">Stream</span>
          <select disabled={!canEdit} value={a.stream ?? ""} onChange={(e) => set("stream", (e.target.value || null) as Action["stream"])} className="input">
            <option value="">General</option>
            {STREAMS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
          </select></label>
      </div>

      <label className="block"><span className="label">Detail</span>
        <textarea disabled={!canEdit} rows={6} value={a.description ?? ""} onChange={(e) => set("description", e.target.value)} className="input" /></label>

      {canEdit && (
        <div className="flex items-center gap-2">
          <button onClick={save} disabled={!dirty || saving} className="btn-primary">{saving ? "Saving…" : "Save"}</button>
          {a.status !== "done" && (
            <button onClick={() => setA({ ...a, status: "done" })} className="btn-ghost">Mark done</button>
          )}
          {err && <span className="text-sm text-red-600">{err}</span>}
        </div>
      )}

      <DoneBanner actionId={action.id} canEdit={canEdit} />

      <AgentPanel action={action} />

      <div>
        <h3 className="label">Updates</h3>
        <div className="space-y-2">
          {comments.map((c) => (
            <div key={c.id} className="rounded-lg bg-gray-50 p-2 text-sm">
              <div className="mb-0.5 text-[11px] text-gray-500">{who(c.author_id, c.author_text)} · {fmtDate(c.created_at.slice(0, 10))}</div>
              <div className="whitespace-pre-wrap">{withMentions(c.body, (c as { mentions?: { name: string }[] }).mentions ?? [])}</div>
              {(c as { asana_error?: string | null }).asana_error && !(c as { asana_story_gid?: string | null }).asana_story_gid && <div className="text-[10px] text-amber-700">Not in Asana yet; it will be retried on the next sync.</div>}
            </div>
          ))}
          {comments.length === 0 && <p className="text-xs text-gray-400">No updates yet.</p>}
        </div>
        <div className="mt-2"><MentionBox actionId={a.id} linked={!!a.asana_gid} disabled={!me} /></div>
      </div>
    </div>
  );
}

// the tagged names in a comment, shown as mentions
function withMentions(body: string, mentions: { name: string }[]) {
  if (!mentions.length) return body;
  const names = mentions.map((m) => `@${m.name}`).sort((a, b) => b.length - a.length);
  // walk the text, cutting out each tagged name (longest first)
  const out: (string | JSX.Element)[] = [];
  let rest = body;
  for (let guard = 0; rest && guard < 200; guard++) {
    let at = -1, hit = "";
    for (const n of names) { const i = rest.indexOf(n); if (i >= 0 && (at < 0 || i < at)) { at = i; hit = n; } }
    if (at < 0) { out.push(rest); break; }
    if (at > 0) out.push(rest.slice(0, at));
    out.push(<span key={guard} className="rounded bg-brand-50 px-0.5 font-semibold text-brand-700">{hit}</span>);
    rest = rest.slice(at + hit.length);
  }
  return out;
}
