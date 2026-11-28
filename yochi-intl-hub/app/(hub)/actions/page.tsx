"use client";

import { useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { useActions, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { STREAMS, dueState, isOpen } from "@/lib/format";
import ActionList from "@/components/ActionList";
import NewActionModal from "@/components/NewActionModal";
import BulkRun from "@/components/BulkRun";
import { Section } from "@/components/ui";

export default function ActionsPage() {
  const params = useSearchParams();
  const { data: me } = useMe();
  const { data: actions = [], isLoading } = useActions();
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const [q, setQ] = useState("");
  const [market, setMarket] = useState(params.get("market") ?? "");
  const [owner, setOwner] = useState(params.get("owner") ?? "");
  const [stream, setStream] = useState("");
  const [status, setStatus] = useState(params.get("status") ?? "open");
  const [due, setDue] = useState(params.get("due") ?? "");
  const [requested, setRequested] = useState(params.get("requested") ?? "");
  const [showNew, setShowNew] = useState(false);

  const list = useMemo(() => {
    const term = q.trim().toLowerCase();
    return actions.filter((a) => {
      if (status === "open" && !isOpen(a)) return false;
      if (status && status !== "open" && status !== "all" && a.status !== status) return false;
      if (market === "group" ? a.market_id : market && markets.find((m) => m.code === market)?.id !== a.market_id) return false;
      if (owner === "me" ? a.assignee_id !== me?.id : owner && a.assignee_id !== owner) return false;
      if (stream && a.stream !== stream) return false;
      if (due && dueState(a) !== due) return false;
      if (requested && !(a.requested_by ?? "").toLowerCase().includes(requested.toLowerCase())) return false;
      if (term && !(`${a.title} ${a.description ?? ""} ${a.assignee_text ?? ""}`.toLowerCase().includes(term))) return false;
      return true;
    });
  }, [actions, q, market, owner, stream, status, due, requested, markets, me]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Action log</h1>
          <p className="text-sm text-gray-500">Every action across every market, including the international tasks synced with Asana.</p>
        </div>
        <div className="flex items-start gap-3">
          {me?.role === "admin" && <BulkRun actionIds={list.filter(isOpen).map((a) => a.id)} />}
          {(me?.role === "admin" || me?.role === "member") && <button onClick={() => setShowNew(true)} className="btn-primary">+ New action</button>}
        </div>
      </div>
      <div className="card grid gap-2 p-3 md:grid-cols-7">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search…" className="input md:col-span-2" />
        <select value={market} onChange={(e) => setMarket(e.target.value)} className="input">
          <option value="">All markets</option><option value="group">Group-wide</option>
          {markets.map((m) => <option key={m.id} value={m.code}>{m.name}</option>)}
        </select>
        <select value={owner} onChange={(e) => setOwner(e.target.value)} className="input">
          <option value="">Anyone</option><option value="me">Me</option>
          {people.map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
        </select>
        <select value={stream} onChange={(e) => setStream(e.target.value)} className="input">
          <option value="">All streams</option>
          {STREAMS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
        </select>
        <select value={status} onChange={(e) => setStatus(e.target.value)} className="input">
          <option value="open">Open (not done)</option><option value="all">All</option>
          <option value="in_progress">In progress</option><option value="waiting">Waiting</option><option value="done">Done</option>
        </select>
        <select value={due} onChange={(e) => setDue(e.target.value)} className="input">
          <option value="">Any date</option><option value="overdue">Overdue</option><option value="soon">Next 14 days</option>
          <option value="later">Later</option><option value="none">No date</option>
        </select>
      </div>
      {requested && (
        <div className="text-sm">Showing actions requested by <b>{requested}</b>. <button className="text-brand-600 underline" onClick={() => setRequested("")}>Clear</button></div>
      )}
      <Section title={isLoading ? "Loading…" : `${list.length} action${list.length === 1 ? "" : "s"}`}>
        <ActionList actions={list} empty="No actions match these filters." />
      </Section>
      {showNew && <NewActionModal onClose={() => setShowNew(false)} />}
    </div>
  );
}
