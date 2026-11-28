"use client";

import { useState } from "react";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useIssues, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { STREAMS, fmtDate, streamLabel } from "@/lib/format";
import type { Issue } from "@/lib/types";
import { Empty, Modal, Pill, Section } from "@/components/ui";

const SEV = { critical: "text-red-700", high: "text-red-600", medium: "text-amber-700", low: "text-gray-500" } as const;

export default function IssuesPage() {
  const { data: me } = useMe();
  const { data: issues = [] } = useIssues();
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const [show, setShow] = useState<"open" | "all">("open");
  const [edit, setEdit] = useState<Partial<Issue> | null>(null);
  const canEdit = me?.role === "admin" || me?.role === "member";
  const list = issues.filter((i) => show === "all" || i.status !== "resolved");

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Issues log</h1>
          <p className="text-sm text-gray-500">Risks and problems being worked on, who owns them and how they were resolved.</p>
        </div>
        <div className="flex gap-2">
          <select value={show} onChange={(e) => setShow(e.target.value as "open" | "all")} className="input w-auto">
            <option value="open">Open + monitoring</option><option value="all">All incl. resolved</option>
          </select>
          {canEdit && <button onClick={() => setEdit({ severity: "medium", status: "open" })} className="btn-primary">+ Log issue</button>}
        </div>
      </div>
      <Section title={`${list.length} issue${list.length === 1 ? "" : "s"}`}>
        {list.length === 0 ? <Empty>No issues.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-[11px] uppercase text-gray-500">
                <th className="py-1">Severity</th><th>Issue</th><th>Market</th><th>Stream</th><th>Owner</th><th>Raised</th><th>Status</th></tr></thead>
              <tbody className="divide-y divide-gray-100">
                {list.map((i) => (
                  <tr key={i.id} onClick={() => canEdit && setEdit(i)} className={canEdit ? "cursor-pointer hover:bg-gray-50" : ""}>
                    <td className={`py-2 text-[11px] font-bold uppercase ${SEV[i.severity]}`}>{i.severity}</td>
                    <td className="max-w-md"><div className="font-medium">{i.title}</div>
                      {i.description && <div className="text-xs text-gray-500">{i.description}</div>}
                      {i.resolution && <div className="text-xs text-emerald-700">Resolved: {i.resolution}</div>}</td>
                    <td className="text-xs">{markets.find((m) => m.id === i.market_id)?.name ?? "Group-wide"}</td>
                    <td className="text-xs">{streamLabel(i.stream)}</td>
                    <td className="text-xs">{people.find((p) => p.id === i.owner_id)?.full_name ?? i.owner_text ?? "—"}</td>
                    <td className="text-xs">{fmtDate(i.raised_at)}</td>
                    <td><Pill status={i.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
      {edit && <IssueModal issue={edit} onClose={() => setEdit(null)} />}
    </div>
  );
}

function IssueModal({ issue, onClose }: { issue: Partial<Issue>; onClose: () => void }) {
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const [f, setF] = useState<Partial<Issue>>(issue);
  const [err, setErr] = useState<string | null>(null);
  const set = (k: keyof Issue, v: unknown) => setF({ ...f, [k]: v });

  async function save(e: React.FormEvent) {
    e.preventDefault();
    const row = {
      title: f.title, description: f.description ?? null, market_id: f.market_id ?? null, stream: f.stream ?? null,
      severity: f.severity, status: f.status, owner_id: f.owner_id ?? null, owner_text: f.owner_text ?? null,
      raised_by: f.raised_by ?? null, resolution: f.resolution ?? null,
      resolved_at: f.status === "resolved" ? f.resolved_at ?? new Date().toISOString().slice(0, 10) : null,
    };
    try {
      if (f.id) await must(sb().from("issues").update(row).eq("id", f.id));
      else await must(sb().from("issues").insert(row));
      await invalidate("issues");
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <Modal title={f.id ? "Issue" : "Log an issue"} onClose={onClose}>
      <form onSubmit={save} className="space-y-3">
        <input required value={f.title ?? ""} onChange={(e) => set("title", e.target.value)} placeholder="Issue" className="input" />
        <textarea rows={3} value={f.description ?? ""} onChange={(e) => set("description", e.target.value)} placeholder="What is the problem and why it matters" className="input" />
        <div className="grid grid-cols-2 gap-3">
          <select value={f.market_id ?? ""} onChange={(e) => set("market_id", e.target.value || null)} className="input">
            <option value="">Group-wide</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <select value={f.stream ?? ""} onChange={(e) => set("stream", e.target.value || null)} className="input">
            <option value="">General</option>{STREAMS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
          </select>
          <select value={f.severity} onChange={(e) => set("severity", e.target.value)} className="input">
            <option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="critical">Critical</option>
          </select>
          <select value={f.status} onChange={(e) => set("status", e.target.value)} className="input">
            <option value="open">Open</option><option value="monitoring">Monitoring</option><option value="resolved">Resolved</option>
          </select>
          <select value={f.owner_id ?? ""} onChange={(e) => set("owner_id", e.target.value || null)} className="input">
            <option value="">Owner (Hub user)…</option>{people.map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
          </select>
          <input value={f.owner_text ?? ""} onChange={(e) => set("owner_text", e.target.value)} placeholder="…or external owner" className="input" />
        </div>
        {f.status === "resolved" && (
          <textarea rows={2} value={f.resolution ?? ""} onChange={(e) => set("resolution", e.target.value)} placeholder="How was it resolved?" className="input" />
        )}
        {err && <p className="text-sm text-red-600">{err}</p>}
        <div className="flex justify-end gap-2"><button type="button" onClick={onClose} className="btn-ghost">Cancel</button><button className="btn-primary">Save</button></div>
      </form>
    </Modal>
  );
}
