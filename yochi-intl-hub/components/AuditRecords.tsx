"use client";

// Market entry audit, documents and set-up (intl.audit_records): every document the market should hold with its
// SharePoint link, whether it is executed and what to note; and the advisers, systems and operating set-up.
// People correct the status, tick REVIEWED, and tick ISSUE DEALT WITH once an issue is resolved.
import { useState } from "react";
import { sb } from "@/lib/supabase/client";
import { Empty } from "@/components/ui";

export type Rec = {
  id: string; market_id: string | null; section: "documents" | "setup"; category: string; title: string; counterparty: string | null; doc_date: string | null;
  status: string; sharepoint_path: string | null; url: string | null; issues: string | null; notes: string | null; reviewed: boolean; reviewed_by: string | null;
  reviewed_at: string | null; issue_cleared: boolean; cleared_by: string | null; source: string; sort: number;
};
export type RecReview = { market_id: string | null; summary: string; reviewed_on: string; created_at: string };

export const DOC_CATS: Record<string, string> = {
  formation: "Company formation", governance: "Governance & resolutions", agreements: "Agreements", property: "Property & leases", ip: "Trade marks & IP",
  regulatory: "Licences & registrations", banking: "Banking", insurance: "Insurance", finance: "Financial records", plans: "Business plans & papers", employment: "Employment",
};
export const SETUP_CATS: Record<string, string> = { advisers: "Local advisers", systems: "Systems", operations: "Operations" };
const DOC_STATUS: Record<string, [string, string]> = {
  executed: ["Executed", "bg-emerald-100 text-emerald-800"], final: ["Final (no signature needed)", "bg-emerald-50 text-emerald-700"], part_signed: ["Part signed", "bg-amber-100 text-amber-800"], unsigned: ["Unsigned", "bg-amber-100 text-amber-800"],
  draft: ["Draft only", "bg-amber-100 text-amber-800"], superseded: ["Superseded", "bg-gray-100 text-gray-600"], not_found: ["Not saved", "bg-red-100 text-red-800"],
  not_needed: ["Not needed", "bg-gray-100 text-gray-600"], unclear: ["Unclear", "bg-sky-100 text-sky-800"],
};
const SETUP_STATUS: Record<string, [string, string]> = {
  in_place: ["In place", "bg-emerald-100 text-emerald-800"], partial: ["Partial", "bg-amber-100 text-amber-800"], missing: ["Missing", "bg-red-100 text-red-800"],
  unknown: ["Unknown", "bg-sky-100 text-sky-800"], not_needed: ["Not needed", "bg-gray-100 text-gray-600"],
};
export const isGap = (r: Rec) => ["not_found", "missing", "unknown", "unclear", "draft", "unsigned", "part_signed", "partial"].includes(r.status);
export const openIssue = (r: Rec) => !!r.issues && !r.issue_cleared;
const fmt = (s: string | null) => (!s ? "" : (s.length > 10 ? new Date(s) : new Date(`${s}T12:00:00`)).toLocaleDateString("en-AU", { timeZone: s.length > 10 ? "Australia/Melbourne" : undefined, day: "numeric", month: "short", year: "2-digit" }));

export function AuditRecords({ section, marketId, recs, review, canWrite, admin, onChange }: {
  section: "documents" | "setup"; marketId: string | null; recs: Rec[]; review: RecReview | undefined; canWrite: boolean; admin: boolean; onChange: () => void;
}) {
  const [show, setShow] = useState<"all" | "attention" | "unreviewed">("attention");
  const [err, setErr] = useState("");
  const cats = section === "documents" ? DOC_CATS : SETUP_CATS;
  const statuses = section === "documents" ? DOC_STATUS : SETUP_STATUS;
  const mine = recs.filter((r) => r.section === section);
  const list = mine.filter((r) => show === "all" || (show === "attention" ? isGap(r) || openIssue(r) : !r.reviewed));
  async function patch(id: string, c: Partial<Rec>) {
    const { error } = await sb().from("audit_records").update(c).eq("id", id);
    setErr(error?.message ?? ""); onChange();
  }
  async function remove(r: Rec) {
    if (!window.confirm(`Remove "${r.title}"?`)) return;
    const { error } = await sb().from("audit_records").delete().eq("id", r.id);
    setErr(error?.message ?? ""); onChange();
  }
  const n = (f: (r: Rec) => boolean) => mine.filter(f).length;
  return (
    <div>
      {review && <p className="mb-3 rounded bg-gray-50 p-2 text-xs text-gray-700"><b>Review of the SharePoint records ({fmt(review.reviewed_on)}):</b> {review.summary}</p>}
      {mine.length > 0 && (
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-600">
          {section === "documents"
            ? <><span><b className="text-emerald-700">{n((r) => r.status === "executed")}</b> executed</span><span><b className="text-amber-700">{n((r) => ["draft", "unsigned", "part_signed"].includes(r.status))}</b> not fully signed</span><span><b className="text-red-700">{n((r) => r.status === "not_found")}</b> not saved</span></>
            : <><span><b className="text-emerald-700">{n((r) => r.status === "in_place")}</b> in place</span><span><b className="text-amber-700">{n((r) => r.status === "partial")}</b> partial</span><span><b className="text-red-700">{n((r) => r.status === "missing")}</b> missing</span><span><b className="text-sky-700">{n((r) => r.status === "unknown")}</b> unknown</span></>}
          <span><b className="text-amber-700">{n(openIssue)}</b> issues open</span>
          <span>{n((r) => r.reviewed)} of {mine.length} reviewed</span>
        </div>
      )}
      <div className="mb-3 flex gap-1 text-xs">
        {(["attention", "all", "unreviewed"] as const).map((v) => <button key={v} onClick={() => setShow(v)} className={`rounded px-2 py-1 ${show === v ? "bg-gray-900 text-white" : "bg-gray-100"}`}>{v === "attention" ? "Needs attention" : v === "all" ? "Everything" : "Not yet reviewed"}</button>)}
      </div>
      {err && <p className="mb-2 text-xs text-red-700">{err}</p>}
      {!mine.length ? <Empty>No {section === "documents" ? "document checklist" : "adviser and systems review"} yet for this market.</Empty> : !list.length ? <p className="text-sm text-gray-500">{show === "attention" ? "Nothing needs attention." : "None."}</p> : (
        <div className="space-y-5">
          {Object.keys(cats).filter((c) => list.some((r) => r.category === c)).map((c) => (
            <div key={c}>
              <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{cats[c]}</h3>
              <ul className="divide-y divide-gray-100 rounded border border-gray-200">
                {list.filter((r) => r.category === c).map((r) => <RecRow key={r.id} r={r} statuses={statuses} canWrite={canWrite} admin={admin} patch={patch} remove={() => remove(r)} />)}
              </ul>
            </div>
          ))}
        </div>
      )}
      {canWrite && <AddRec section={section} marketId={marketId} cats={cats} statuses={statuses} onDone={(e) => { setErr(e); onChange(); }} />}
    </div>
  );
}

function RecRow({ r, statuses, canWrite, admin, patch, remove }: { r: Rec; statuses: Record<string, [string, string]>; canWrite: boolean; admin: boolean; patch: (id: string, c: Partial<Rec>) => void; remove: () => void }) {
  const [open, setOpen] = useState(false);
  const [label, cls] = statuses[r.status] ?? [r.status, "bg-gray-100"];
  return (
    <li className="px-3 py-2 text-sm">
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-[220px] flex-1">
          <div className="flex flex-wrap items-center gap-2">
            {r.url ? <a href={r.url} target="_blank" rel="noreferrer" className="font-medium text-brand-700 underline">{r.title}</a> : <span className="font-medium">{r.title}</span>}
            {canWrite
              ? <select value={r.status} onChange={(e) => patch(r.id, { status: e.target.value })} className={`rounded px-1 py-0.5 text-[11px] ${cls}`} aria-label="Status">{Object.entries(statuses).map(([k, [l]]) => <option key={k} value={k}>{l}</option>)}</select>
              : <span className={`rounded px-1 text-[11px] ${cls}`}>{label}</span>}
          </div>
          <div className="mt-0.5 flex flex-wrap gap-x-2 text-xs text-gray-500">
            {r.counterparty && <span>{r.counterparty}</span>}
            {r.doc_date && <span>{fmt(r.doc_date)}</span>}
            {r.source === "manual" && <span className="rounded bg-gray-100 px-1">added by hand</span>}
          </div>
          {r.issues && <p className={`mt-1 text-xs ${r.issue_cleared ? "text-gray-400 line-through" : "text-amber-800"}`}>⚠ {r.issues}</p>}
          {(r.notes || r.sharepoint_path) && <button onClick={() => setOpen(!open)} className="mt-0.5 text-xs text-gray-500 underline">{open ? "Less" : "Details"}</button>}
        </div>
        <div className="flex gap-1">
          <Tick label="Reviewed" on={r.reviewed} by={r.reviewed_by} disabled={!canWrite} onChange={(v) => patch(r.id, { reviewed: v })} />
          {r.issues && <Tick label="Issue dealt with" on={r.issue_cleared} by={r.cleared_by} disabled={!canWrite} onChange={(v) => patch(r.id, { issue_cleared: v })} />}
        </div>
      </div>
      {open && (
        <div className="mt-2 space-y-1 break-words rounded bg-gray-50 p-2 text-xs text-gray-700">
          {r.notes && <p className="whitespace-pre-wrap">{r.notes}</p>}
          {r.sharepoint_path && <p className="break-all text-gray-500">SharePoint: {r.sharepoint_path}</p>}
          {canWrite && <EditLink r={r} patch={patch} />}
          {admin && <button onClick={remove} className="btn-ghost text-xs text-red-700">Remove</button>}
        </div>
      )}
    </li>
  );
}

function EditLink({ r, patch }: { r: Rec; patch: (id: string, c: Partial<Rec>) => void }) {
  const [v, setV] = useState(r.url ?? "");
  return (
    <div className="flex gap-1 pt-1">
      <input value={v} onChange={(e) => setV(e.target.value)} placeholder="SharePoint link to the saved copy" className="input flex-1" />
      <button disabled={v === (r.url ?? "") || (!!v && !/^https:\/\//.test(v))} onClick={() => patch(r.id, { url: v || null })} className="btn-ghost text-xs">Save link</button>
    </div>
  );
}

function Tick({ label, on, by, disabled, onChange }: { label: string; on: boolean; by: string | null; disabled: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className={`flex min-w-[84px] flex-col items-center text-center text-[11px] ${disabled ? "opacity-60" : "cursor-pointer"}`} title={on && by ? `${label} - ${by}` : label}>
      <input type="checkbox" checked={on} disabled={disabled} onChange={(e) => onChange(e.target.checked)} className="h-4 w-4 accent-emerald-600" aria-label={label} />
      <span className={on ? "text-emerald-700" : "text-gray-500"}>{label}</span>
      {on && by && <span className="max-w-[84px] truncate text-gray-400">{by}</span>}
    </label>
  );
}

function AddRec({ section, marketId, cats, statuses, onDone }: { section: "documents" | "setup"; marketId: string | null; cats: Record<string, string>; statuses: Record<string, [string, string]>; onDone: (err: string) => void }) {
  const first = Object.keys(cats)[0];
  const blank = { category: first, title: "", counterparty: "", status: section === "documents" ? "executed" : "in_place", url: "", issues: "" };
  const [open, setOpen] = useState(false);
  const [f, setF] = useState(blank);
  if (!open) return <button onClick={() => setOpen(true)} className="btn-ghost mt-3 text-xs">+ Add {section === "documents" ? "a document" : "an adviser or system"}</button>;
  async function add() {
    const { error } = await sb().from("audit_records").insert({
      market_id: marketId, section, category: f.category, title: f.title.trim(), counterparty: f.counterparty.trim() || null, status: f.status,
      url: f.url.trim() || null, issues: f.issues.trim() || null, source: "manual", sort: 9000,
    });
    onDone(error ? (/duplicate|unique/i.test(error.message) ? "That is already on the list" : error.message) : "");
    if (!error) { setF(blank); setOpen(false); }
  }
  return (
    <div className="mt-3 grid gap-2 rounded border border-gray-200 p-2 text-sm md:grid-cols-6">
      <select value={f.category} onChange={(e) => setF({ ...f, category: e.target.value })} className="input" aria-label="Category">{Object.entries(cats).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
      <input value={f.title} onChange={(e) => setF({ ...f, title: e.target.value })} placeholder={section === "documents" ? "Document" : "Adviser / system"} className="input md:col-span-2" />
      <input value={f.counterparty} onChange={(e) => setF({ ...f, counterparty: e.target.value })} placeholder={section === "documents" ? "Other party" : "Provider"} className="input" />
      <select value={f.status} onChange={(e) => setF({ ...f, status: e.target.value })} className="input" aria-label="Status">{Object.entries(statuses).map(([k, [l]]) => <option key={k} value={k}>{l}</option>)}</select>
      <input value={f.url} onChange={(e) => setF({ ...f, url: e.target.value })} placeholder="SharePoint link" className="input" />
      <input value={f.issues} onChange={(e) => setF({ ...f, issues: e.target.value })} placeholder="Issue to note (optional)" className="input md:col-span-4" />
      <div className="flex gap-1 md:col-span-2">
        <button disabled={!f.title.trim() || (!!f.url && !/^https:\/\//.test(f.url))} onClick={add} className="btn-primary">Add</button>
        <button onClick={() => setOpen(false)} className="btn-ghost">Cancel</button>
      </div>
    </div>
  );
}
