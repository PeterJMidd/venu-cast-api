"use client";

// Outbox: every email draft the Hub has prepared, in one place. Edit it here, then "Open in Outlook" opens a
// pre-filled message that YOU send - the Hub never sends email. Edits teach the Hub how you write.
import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { differenceInCalendarDays, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty } from "@/components/ui";

type D = { id: string; action_id: string; kind: string; to_addresses: string | null; cc_addresses: string | null; subject: string; body: string; status: string;
  created_at: string; edited_at: string | null; actions: { title: string; market_id: string | null; due_date: string | null; assignee_id: string | null } | null };
const KIND: Record<string, string> = { chase: "Chase", task: "From a task", notice: "Late-payment notice" };

const composeUrl = (d: { to_addresses: string | null; cc_addresses: string | null; subject: string; body: string }) =>
  "https://outlook.office.com/mail/deeplink/compose?" + new URLSearchParams({
    ...(d.to_addresses ? { to: d.to_addresses } : {}), ...(d.cc_addresses ? { cc: d.cc_addresses } : {}), subject: d.subject, body: d.body,
  }).toString().replace(/\+/g, "%20");

export default function OutboxPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const { data: drafts = [], isLoading } = useQuery({
    queryKey: ["email_drafts", "outbox"],
    queryFn: async () => (await must(sb().from("email_drafts").select("*, actions(title,market_id,due_date,assignee_id)").eq("status", "draft").order("created_at").limit(500))) as D[],
  });
  const [kind, setKind] = useState("");
  const [mine, setMine] = useState(false);
  const shown = useMemo(() => drafts.filter((d) => (!kind || d.kind === kind) && (!mine || d.actions?.assignee_id === me?.id)), [drafts, kind, mine, me]);
  const mk = (id: string | null | undefined) => (id ? markets.find((m) => m.id === id)?.code ?? "" : "Group");
  const today = new Date();

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Outbox</h1>
        <p className="mt-1 max-w-3xl text-sm text-gray-600">
          Every email the Hub has drafted, oldest first. Check or edit it here, then <b>Open in Outlook</b> opens a ready message for you to send. The Hub never sends email.
          When you edit a draft, the Hub keeps its own version and learns from what you changed. Drafts expire when their task closes or the wait they chase ends.
        </p>
      </div>
      <div className="card flex flex-wrap items-center gap-2 p-3 text-sm">
        <select value={kind} onChange={(e) => setKind(e.target.value)} className="input w-auto">
          <option value="">All drafts ({drafts.length})</option>
          {Object.entries(KIND).map(([k, v]) => <option key={k} value={k}>{v} ({drafts.filter((d) => d.kind === k).length})</option>)}
        </select>
        <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={mine} onChange={(e) => setMine(e.target.checked)} /> Only my tasks</label>
      </div>
      {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : shown.length === 0 ? <Empty>Nothing waiting to be sent.</Empty> : (
        <ul className="space-y-3">
          {shown.map((d) => <DraftRow key={d.id + (d.edited_at ?? "")} d={d} canEdit={canEdit} market={mk(d.actions?.market_id)}
            age={differenceInCalendarDays(today, parseISO(d.created_at))} meId={me?.id ?? null} onChange={() => invalidate("email_drafts", "waits")} />)}
        </ul>
      )}
    </div>
  );
}

function DraftRow({ d, canEdit, market, age, meId, onChange }: { d: D; canEdit: boolean; market: string; age: number; meId: string | null; onChange: () => void }) {
  const [edit, setEdit] = useState(false);
  const [f, setF] = useState({ to_addresses: d.to_addresses ?? "", cc_addresses: d.cc_addresses ?? "", subject: d.subject, body: d.body });
  const [err, setErr] = useState<string | null>(null);
  const changed = f.to_addresses !== (d.to_addresses ?? "") || f.cc_addresses !== (d.cc_addresses ?? "") || f.subject !== d.subject || f.body !== d.body;
  async function save() {
    try {
      await must(sb().from("email_drafts").update({ to_addresses: f.to_addresses.trim() || null, cc_addresses: f.cc_addresses.trim() || null, subject: f.subject, body: f.body, edited_by: meId }).eq("id", d.id).select("id"));
      setEdit(false); onChange();
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  }
  async function mark(status: "used" | "discarded") {
    await must(sb().from("email_drafts").update({ status }).eq("id", d.id).select("id"));
    onChange();
  }
  const current = edit ? f : { to_addresses: d.to_addresses, cc_addresses: d.cc_addresses, subject: d.subject, body: d.body };
  return (
    <li className="card space-y-2 p-3 text-sm">
      <div className="flex flex-wrap items-start gap-2">
        <div className="min-w-0 flex-1">
          <p className="font-medium">{d.subject}</p>
          <p className="text-xs text-gray-500">
            {KIND[d.kind] ?? d.kind} · <Link href={`/outbox?action=${d.action_id}`} className="text-brand-700 underline">{d.actions?.title}</Link> · {market}
            {" "}· drafted {age === 0 ? "today" : `${age} day${age === 1 ? "" : "s"} ago`}{d.edited_at ? " · edited" : ""}
          </p>
          <p className="text-xs text-gray-600">To: {d.to_addresses || <span className="text-amber-700">add a recipient</span>}{d.cc_addresses ? ` · Cc: ${d.cc_addresses}` : ""}</p>
        </div>
      </div>
      {edit ? (
        <div className="space-y-1">
          <input value={f.to_addresses} onChange={(e) => setF({ ...f, to_addresses: e.target.value })} placeholder="To (separate with ;)" className="input w-full text-xs" />
          <input value={f.cc_addresses} onChange={(e) => setF({ ...f, cc_addresses: e.target.value })} placeholder="Cc" className="input w-full text-xs" />
          <input value={f.subject} onChange={(e) => setF({ ...f, subject: e.target.value })} className="input w-full text-xs" />
          <textarea value={f.body} onChange={(e) => setF({ ...f, body: e.target.value })} rows={12} className="input w-full text-xs" />
          <div className="flex gap-2">
            <button disabled={!changed} onClick={save} className="btn-primary py-0.5 text-xs">Save</button>
            <button onClick={() => { setEdit(false); setF({ to_addresses: d.to_addresses ?? "", cc_addresses: d.cc_addresses ?? "", subject: d.subject, body: d.body }); }} className="btn-ghost py-0.5 text-xs">Cancel</button>
            {err && <span className="text-xs text-red-600">{err}</span>}
          </div>
        </div>
      ) : <pre className="max-h-48 overflow-y-auto whitespace-pre-wrap rounded bg-gray-50 p-2 font-sans text-xs text-gray-800">{d.body}</pre>}
      {canEdit && !edit && (
        <div className="flex flex-wrap gap-3 text-xs">
          <a href={composeUrl(current)} target="_blank" rel="noreferrer" onClick={() => mark("used")} className="font-medium text-brand-700 underline">Open in Outlook</a>
          <button onClick={() => setEdit(true)} className="text-brand-700 underline">Edit</button>
          <button onClick={() => navigator.clipboard.writeText(`Subject: ${d.subject}\n\n${d.body}`)} className="text-brand-700 underline">Copy</button>
          <button onClick={() => mark("discarded")} className="text-gray-500 underline">Discard</button>
        </div>
      )}
    </li>
  );
}
