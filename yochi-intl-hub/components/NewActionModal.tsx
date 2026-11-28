"use client";

import { useState } from "react";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useProfiles } from "@/lib/hooks";
import { STREAMS } from "@/lib/format";
import { Modal } from "./ui";

export default function NewActionModal({ onClose, marketId }: { onClose: () => void; marketId?: string }) {
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const [f, setF] = useState({
    title: "", description: "", market_id: marketId ?? "", stream: "", assignee_id: "", assignee_text: "",
    due_date: "", priority: "normal", requested_by: "",
  });
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f, v: string) => setF({ ...f, [k]: v });

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      await must(sb().from("actions").insert({
        title: f.title.trim(), description: f.description || null, market_id: f.market_id || null,
        stream: f.stream || null, assignee_id: f.assignee_id || null, assignee_text: f.assignee_text || null,
        due_date: f.due_date || null, priority: f.priority, requested_by: f.requested_by || null, source: "manual",
      }));
      await invalidate("actions");
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <Modal title="New action" onClose={onClose}>
      <form onSubmit={submit} className="space-y-3">
        <input required autoFocus value={f.title} onChange={(e) => set("title", e.target.value)} placeholder="What needs to happen?" className="input" />
        <textarea rows={3} value={f.description} onChange={(e) => set("description", e.target.value)} placeholder="Detail (optional)" className="input" />
        <div className="grid grid-cols-2 gap-3">
          <select value={f.market_id} onChange={(e) => set("market_id", e.target.value)} className="input">
            <option value="">Group-wide</option>
            {markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <select value={f.stream} onChange={(e) => set("stream", e.target.value)} className="input">
            <option value="">Stream…</option>
            {STREAMS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
          </select>
          <select value={f.assignee_id} onChange={(e) => set("assignee_id", e.target.value)} className="input">
            <option value="">Owner (Hub user)…</option>
            {people.filter((p) => p.is_active).map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
          </select>
          <input value={f.assignee_text} onChange={(e) => set("assignee_text", e.target.value)} placeholder="…or external owner" className="input" />
          <input type="date" value={f.due_date} onChange={(e) => set("due_date", e.target.value)} className="input" />
          <select value={f.priority} onChange={(e) => set("priority", e.target.value)} className="input">
            <option value="low">Low</option><option value="normal">Normal</option><option value="high">High</option><option value="urgent">Urgent</option>
          </select>
          <input value={f.requested_by} onChange={(e) => set("requested_by", e.target.value)} placeholder="Requested by (e.g. Janine)" className="input col-span-2" />
        </div>
        {err && <p className="text-sm text-red-600">{err}</p>}
        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} className="btn-ghost">Cancel</button>
          <button disabled={busy || !f.title.trim()} className="btn-primary">{busy ? "Saving…" : "Create"}</button>
        </div>
        <p className="text-[11px] text-gray-400">Group-wide and market actions also appear in the linked Asana project once the sync runs.</p>
      </form>
    </Modal>
  );
}
