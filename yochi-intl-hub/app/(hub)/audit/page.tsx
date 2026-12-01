"use client";

// Audit checklist: for every market (and the group), what the law requires of our entities - tax, company law, payroll,
// accounting and audit, licences and regulatory, agreements - as tick boxes: LODGED, CHECKED, SAVED in SharePoint.
// The Hub drafts each market's list from research (lib/auditchecklist.ts) and suggests the saved copy; people tick.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { selectAll } from "@/lib/pages";
import { Empty, Section } from "@/components/ui";
import { AuditRecords, isGap, openIssue, type Rec, type RecReview } from "@/components/AuditRecords";

const AREAS = ["tax", "company", "payroll", "accounting", "regulatory", "agreements"] as const;
const AREA_LABEL: Record<string, string> = { tax: "Tax", company: "Company law", payroll: "Payroll & employment", accounting: "Accounting & audit", regulatory: "Licences & regulatory", agreements: "Agreements" };
const FREQ: Record<string, string> = { once: "Once", monthly: "Monthly", quarterly: "Quarterly", half_yearly: "Half-yearly", annual: "Annual", ongoing: "Ongoing" };
type Item = {
  id: string; market_id: string | null; area: string; title: string; detail: string | null; legal_basis: string | null; source_url: string | null; authority: string | null;
  entity: string | null; owed_by: "us" | "partner"; frequency: string; period: string | null; due_date: string | null; evidence: string | null; applies: "yes" | "uncertain" | "na";
  na_reason: string | null; confidence: string; lodged: boolean; lodged_on: string | null; lodged_by: string | null; checked: boolean; checked_by: string | null; checked_at: string | null;
  saved: boolean; saved_url: string | null; saved_name: string | null; saved_by: string | null; notes: string | null; suggested_url: string | null; suggested_name: string | null;
  suggested_reason: string | null; source: string; sort: number;
};
type Run = { id: string; market_id: string | null; status: string; added: number; updated: number; error: string | null; created_at: string; finished_at: string | null };
const GROUP = "group";
const key = (mid: string | null) => mid ?? GROUP;
// a date (YYYY-MM-DD) as written; a timestamp as its Melbourne date
const d = (s: string | null) => (!s ? "" : (s.length > 10 ? new Date(s) : new Date(`${s}T12:00:00`)).toLocaleDateString("en-AU", { timeZone: s.length > 10 ? "Australia/Melbourne" : undefined, day: "numeric", month: "short", year: "2-digit" }));
const pct = (a: number, b: number) => (b ? Math.round((a / b) * 100) : 0);
const today = () => new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

export default function AuditPage() {
  const { data: me } = useMe();
  const { data: markets } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin", canWrite = me?.role === "admin" || me?.role === "member";
  const { data: items, isLoading } = useQuery({
    queryKey: ["audit_items"],
    queryFn: () => selectAll<Item>((a, b) => sb().from("audit_items").select("*").order("sort").order("id").range(a, b)),
  });
  const { data: runs } = useQuery({
    queryKey: ["audit_runs"],
    queryFn: async () => ((await sb().from("audit_runs").select("id,market_id,status,added,updated,error,created_at,finished_at").order("created_at", { ascending: false }).limit(200)).data ?? []) as Run[],
    refetchInterval: (q) => ((q.state.data as Run[] | undefined)?.some((r) => r.status === "queued" || r.status === "running") ? 15_000 : false),
  });
  const { data: recs } = useQuery({
    queryKey: ["audit_records"],
    queryFn: () => selectAll<Rec>((a, b) => sb().from("audit_records").select("*").order("sort").order("id").range(a, b)),
  });
  const { data: recReviews } = useQuery({
    queryKey: ["audit_record_reviews"],
    queryFn: async () => ((await sb().from("audit_record_reviews").select("market_id,summary,reviewed_on,created_at").order("created_at", { ascending: false }).limit(500)).data ?? []) as RecReview[],
  });
  const [tab, setTab] = useState<"law" | "documents" | "setup">("law");
  const [sel, setSel] = useState<string | null>(null);
  const [show, setShow] = useState<"outstanding" | "all" | "na">("outstanding");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const visible = useMemo(() => (markets ?? []).filter((m) => ["trading", "setting_up", "signed"].includes(m.stage) || (items ?? []).some((i) => i.market_id === m.id)), [markets, items]);
  const rowsFor = (k: string) => (items ?? []).filter((i) => key(i.market_id) === k);
  const lastRun = (k: string) => (runs ?? []).find((r) => key(r.market_id) === k);
  const done = (i: Item) => i.applies === "na" || (i.lodged && i.checked && i.saved);
  const summary = (k: string) => {
    const all = rowsFor(k).filter((i) => i.applies !== "na");
    return { n: all.length, lodged: all.filter((i) => i.lodged).length, checked: all.filter((i) => i.checked).length, saved: all.filter((i) => i.saved).length, open: all.filter((i) => !done(i)).length };
  };
  const recsFor = (k: string) => (recs ?? []).filter((r) => key(r.market_id) === k);
  const docSummary = (k: string) => {
    const r = recsFor(k), docs = r.filter((x) => x.section === "documents" && x.status !== "not_needed" && x.status !== "superseded");
    return { docs: docs.length, executed: docs.filter((x) => x.status === "executed").length, gaps: r.filter(isGap).length, issues: r.filter(openIssue).length };
  };
  const current = sel ??[...visible.map((m) => m.id), GROUP].find((k) => rowsFor(k).length) ?? (visible[0] ? visible[0].id : GROUP);
  const name = (k: string) => (k === GROUP ? "Group (Australian entities)" : markets?.find((m) => m.id === k)?.name ?? "");

  async function post(body: Record<string, unknown>, ok: string) {
    setBusy(true); setMsg("");
    const r = await fetch("/api/audit", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    setMsg(r.ok ? (j.note ?? ok) : j.error ?? `Error ${r.status}`);
    setBusy(false); invalidate("audit_items", "audit_runs");
  }
  async function patch(id: string, change: Partial<Item>) {
    const { error } = await sb().from("audit_items").update(change).eq("id", id);
    if (error) setMsg(error.message);
    invalidate("audit_items");
  }

  if (isLoading) return <p className="text-sm text-gray-500">Loading…</p>;
  const run = lastRun(current);
  const list = rowsFor(current).filter((i) => (show === "na" ? i.applies === "na" : i.applies !== "na" && (show === "all" || !done(i))));
  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Audit checklist</h1>
        <p className="mt-1 max-w-3xl text-sm text-gray-600">A full audit of each market&apos;s entry and compliance, in three tabs. <b>Law &amp; lodgements</b>: what the law and our agreements require of our entities (tax, company law, payroll, accounting and audit, licences and regulatory, agreements). <b>Documents</b>: every document the market should hold, linked to SharePoint, whether it is executed, and any issue. <b>Advisers &amp; systems</b>: local advisers, systems (accounting, POS, inventory, payroll and more) and operating set-up. On the first tab, tick each item when it is <b>lodged</b>, when someone has <b>checked</b> it, and when the copy is <b>saved</b> in SharePoint. The Hub drafts each market&apos;s list from research (verify anything marked uncertain) and suggests the saved copy from the SharePoint index; every tick is recorded with who and when.</p>
      </div>

      <Section title="All markets" action={admin ? <button disabled={busy} onClick={() => post({ queue: "all" }, "Queued")} className="btn-ghost text-xs">Draft or refresh every market</button> : undefined}>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="text-left text-xs text-gray-500"><th className="font-medium">Market</th><th className="text-right font-medium">Items</th><th className="hidden text-right font-medium sm:table-cell">Lodged</th><th className="hidden text-right font-medium sm:table-cell">Checked</th><th className="hidden text-right font-medium sm:table-cell">Saved</th><th className="text-right font-medium">Outstanding</th><th className="hidden text-right font-medium md:table-cell">Documents executed</th><th className="hidden text-right font-medium sm:table-cell">Gaps</th><th className="hidden text-right font-medium sm:table-cell">Issues</th><th className="hidden pl-3 font-medium sm:table-cell">List drafted</th></tr></thead>
            <tbody className="divide-y divide-gray-100">
              {[...visible.map((m) => m.id), GROUP].map((k) => {
                const s = summary(k), r = lastRun(k), ds = docSummary(k);
                return (
                  <tr key={k} onClick={() => setSel(k)} className={`cursor-pointer hover:bg-gray-50 ${k === current ? "bg-brand-50" : ""}`}>
                    <td className="py-1.5 font-medium">{name(k)}</td>
                    <td className="text-right tabular-nums">{s.n || "-"}</td>
                    <td className="hidden text-right tabular-nums sm:table-cell">{s.n ? `${pct(s.lodged, s.n)}%` : ""}</td>
                    <td className="hidden text-right tabular-nums sm:table-cell">{s.n ? `${pct(s.checked, s.n)}%` : ""}</td>
                    <td className="hidden text-right tabular-nums sm:table-cell">{s.n ? `${pct(s.saved, s.n)}%` : ""}</td>
                    <td className={`text-right tabular-nums ${s.open ? "font-semibold text-amber-700" : ""}`}>{s.n ? s.open : ""}</td>
                    <td className="hidden text-right tabular-nums md:table-cell">{ds.docs ? `${ds.executed} of ${ds.docs}` : ""}</td>
                    <td className={`hidden text-right tabular-nums sm:table-cell ${ds.gaps ? "text-red-700" : ""}`}>{ds.docs ? ds.gaps : ""}</td>
                    <td className={`hidden text-right tabular-nums sm:table-cell ${ds.issues ? "text-amber-700" : ""}`}>{ds.docs ? ds.issues : ""}</td>
                    <td className="hidden pl-3 text-xs text-gray-500 sm:table-cell">{r ? (r.status === "done" ? d(r.finished_at) : r.status === "failed" ? "failed" : r.status === "running" ? "researching…" : "queued") : "not yet"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {msg && <p className="mt-2 text-xs text-gray-600">{msg}</p>}
      </Section>

      <Section title={name(current)} action={tab !== "law" ? undefined :
        <div className="flex flex-wrap gap-2">
          {admin && <button disabled={busy || run?.status === "queued" || run?.status === "running"} onClick={() => post({ queue: current }, "Queued: the Hub researches it in the next few minutes (about 5-10 minutes)")} className="btn-ghost text-xs">{rowsFor(current).length ? "Refresh from the law" : "Draft this market's checklist"}</button>}
          {admin && rowsFor(current).length > 0 && <button disabled={busy} onClick={() => post({ match: current }, "Looking for the saved copies in SharePoint - suggestions appear within a minute or two")} className="btn-ghost text-xs">Find saved copies</button>}
        </div>}>
        <div className="mb-3 flex flex-wrap gap-1 border-b border-gray-200 text-sm">
          {([["law", "Law & lodgements"], ["documents", "Documents"], ["setup", "Advisers & systems"]] as const).map(([v, l]) => (
            <button key={v} onClick={() => setTab(v)} className={`-mb-px border-b-2 px-3 py-1.5 ${tab === v ? "border-brand-600 font-medium text-gray-900" : "border-transparent text-gray-500 hover:text-gray-800"}`}>{l}</button>
          ))}
        </div>
        {tab !== "law" ? (
          <AuditRecords section={tab} marketId={current === GROUP ? null : current} recs={recsFor(current)} review={(recReviews ?? []).find((r) => key(r.market_id) === current)}
            canWrite={canWrite} admin={admin} onChange={() => invalidate("audit_records")} />
        ) : <>
        {run && run.status !== "done" &&<p className={`mb-2 rounded px-2 py-1 text-xs ${run.status === "failed" ? "bg-red-50 text-red-800" : "bg-sky-50 text-sky-800"}`}>{run.status === "failed" ? `The last research run failed: ${run.error ?? ""}` : run.status === "running" ? "Researching this market's requirements now…" : "Queued for research."}</p>}
        <div className="mb-3 flex gap-1 text-xs">
          {(["outstanding", "all", "na"] as const).map((v) => <button key={v} onClick={() => setShow(v)} className={`rounded px-2 py-1 ${show === v ? "bg-gray-900 text-white" : "bg-gray-100"}`}>{v === "outstanding" ? "Outstanding" : v === "all" ? "Everything" : "Not applicable"}</button>)}
        </div>
        {!rowsFor(current).length ? <Empty>{admin ? "No checklist yet. Draft it from the law with the button above." : "No checklist yet - an admin can draft it."}</Empty> : !list.length ? <p className="text-sm text-gray-500">{show === "outstanding" ? "Nothing outstanding - every item is lodged, checked and saved." : "None."}</p> : (
          <div className="space-y-5">
            {AREAS.filter((a) => list.some((i) => i.area === a)).map((a) => (
              <div key={a}>
                <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{AREA_LABEL[a]}</h3>
                <ul className="divide-y divide-gray-100 rounded border border-gray-200">
                  {list.filter((i) => i.area === a).map((i) => <Row key={i.id} i={i} canWrite={canWrite} admin={admin} patch={patch} remove={() => post({ remove: i.id }, "Removed")} />)}
                </ul>
              </div>
            ))}
          </div>
        )}
        {canWrite && <AddItem marketId={current === GROUP ? null : current} onAdd={(b) => post({ add: b }, "Added")} />}
        </>}
      </Section>
    </div>
  );
}

function Tick({ label, on, by, disabled, onChange }: { label: string; on: boolean; by: string | null; disabled: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className={`flex min-w-[84px] flex-col items-center text-[11px] ${disabled ? "opacity-60" : "cursor-pointer"}`} title={on && by ? `${label} - ${by}` : label}>
      <input type="checkbox" checked={on} disabled={disabled} onChange={(e) => onChange(e.target.checked)} className="h-4 w-4 accent-emerald-600" aria-label={label} />
      <span className={on ? "text-emerald-700" : "text-gray-500"}>{label}</span>
      {on && by && <span className="max-w-[84px] truncate text-gray-400">{by}</span>}
    </label>
  );
}

function Row({ i, canWrite, admin, patch, remove }: { i: Item; canWrite: boolean; admin: boolean; patch: (id: string, c: Partial<Item>) => void; remove: () => void }) {
  const [open, setOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [link, setLink] = useState(i.suggested_url ?? "");
  const overdue = !i.lodged && i.applies !== "na" && i.due_date && i.due_date < today();
  return (
    <li className="px-3 py-2 text-sm">
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-[220px] flex-1">
          <button onClick={() => setOpen(!open)} className="text-left font-medium hover:underline">{i.title}</button>
          <div className="mt-0.5 flex flex-wrap gap-x-2 text-xs text-gray-500">
            {i.period && <span>{i.period}</span>}
            {i.due_date && <span className={overdue ? "font-semibold text-red-700" : ""}>due {d(i.due_date)}{overdue ? " - overdue" : ""}</span>}
            <span>{FREQ[i.frequency] ?? i.frequency}</span>
            {i.authority && <span>{i.authority}</span>}
            {i.owed_by === "partner" && <span className="rounded bg-violet-100 px-1 text-violet-800">partner files - we check</span>}
            {i.applies === "uncertain" && <span className="rounded bg-amber-100 px-1 text-amber-800">uncertain - verify</span>}
            {i.applies === "na" && <span className="rounded bg-gray-100 px-1">not applicable{i.na_reason ? `: ${i.na_reason}` : ""}</span>}
            {i.source === "manual" && <span className="rounded bg-gray-100 px-1">added by hand</span>}
          </div>
        </div>
        {i.applies !== "na" && (
          <div className="flex gap-1">
            <Tick label="Lodged" on={i.lodged} by={i.lodged_by} disabled={!canWrite} onChange={(v) => patch(i.id, { lodged: v })} />
            <Tick label="Checked" on={i.checked} by={i.checked_by} disabled={!canWrite} onChange={(v) => patch(i.id, { checked: v })} />
            <Tick label="Saved" on={i.saved} by={i.saved_by} disabled={!canWrite} onChange={(v) => (v ? setSaving(true) : patch(i.id, { saved: false, saved_url: null, saved_name: null }))} />
          </div>
        )}
      </div>
      {saving && (
        <div className="mt-2 rounded bg-gray-50 p-2 text-xs">
          <div className="mb-1 text-gray-600">Link to the saved copy in SharePoint{i.evidence ? ` (${i.evidence})` : ""}:</div>
          {i.suggested_url && <div className="mb-1 break-all">The Hub suggests <a href={i.suggested_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{i.suggested_name}</a>{i.suggested_reason ? ` - ${i.suggested_reason}` : ""}. Open it to confirm it is the right copy.</div>}
          <div className="flex gap-1">
            <input value={link} onChange={(e) => setLink(e.target.value)} placeholder="https://yochi.sharepoint.com/..." className="input flex-1" />
            <button disabled={!/^https:\/\//.test(link)} onClick={() => { patch(i.id, { saved: true, saved_url: link, saved_name: link === i.suggested_url ? i.suggested_name : null }); setSaving(false); }} className="btn-primary">Save</button>
            <button onClick={() => setSaving(false)} className="btn-ghost">Cancel</button>
          </div>
        </div>
      )}
      {i.saved && i.saved_url && <div className="mt-1 break-all text-xs"><a href={i.saved_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">Saved copy{i.saved_name ? `: ${i.saved_name.split("/").pop()}` : ""}</a></div>}
      {!i.saved && i.suggested_url && !saving && i.applies !== "na" && <div className="mt-1 break-all text-xs text-gray-500">Possible saved copy: <a href={i.suggested_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{i.suggested_name?.split("/").pop()}</a></div>}
      {open && (
        <div className="mt-2 space-y-1 break-words rounded bg-gray-50 p-2 text-xs text-gray-700">
          {i.detail && <p>{i.detail}</p>}
          {i.entity && <p><b>Entity:</b> {i.entity}</p>}
          {i.evidence && <p><b>Keep on file:</b> {i.evidence}</p>}
          {i.legal_basis && <p><b>Rule:</b> {i.legal_basis}{i.source_url && <> (<a href={i.source_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">source</a>)</>}</p>}
          <p className="text-gray-500">Confidence: {i.confidence}{i.lodged_on ? ` · lodged ${d(i.lodged_on)}` : ""}{i.checked_at ? ` · checked ${d(i.checked_at)} by ${i.checked_by}` : ""}</p>
          {canWrite && (
            <div className="flex flex-wrap gap-2 pt-1">
              {i.applies !== "na"
                ? <button onClick={() => { const why = window.prompt("Why doesn't this apply?"); if (why) patch(i.id, { applies: "na", na_reason: why }); }} className="btn-ghost text-xs">Mark not applicable</button>
                : <button onClick={() => patch(i.id, { applies: "yes", na_reason: null })} className="btn-ghost text-xs">It does apply</button>}
              {i.applies === "uncertain" && <button onClick={() => patch(i.id, { applies: "yes" })} className="btn-ghost text-xs">Confirmed: applies</button>}
              {admin && <button onClick={() => { if (window.confirm(`Remove "${i.title}" from the checklist?`)) remove(); }} className="btn-ghost text-xs text-red-700">Remove</button>}
            </div>
          )}
        </div>
      )}
    </li>
  );
}

function AddItem({ marketId, onAdd }: { marketId: string | null; onAdd: (b: Record<string, unknown>) => void }) {
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({ area: "tax", title: "", evidence: "", period: "", frequency: "annual", owed_by: "us" });
  if (!open) return <button onClick={() => setOpen(true)} className="btn-ghost mt-3 text-xs">+ Add an item</button>;
  return (
    <div className="mt-3 grid gap-2 rounded border border-gray-200 p-2 text-sm md:grid-cols-6">
      <select value={f.area} onChange={(e) => setF({ ...f, area: e.target.value })} className="input" aria-label="Area">{AREAS.map((a) => <option key={a} value={a}>{AREA_LABEL[a]}</option>)}</select>
      <input value={f.title} onChange={(e) => setF({ ...f, title: e.target.value })} placeholder="Requirement" className="input md:col-span-2" />
      <input value={f.evidence} onChange={(e) => setF({ ...f, evidence: e.target.value })} placeholder="What to keep on file" className="input" />
      <input value={f.period} onChange={(e) => setF({ ...f, period: e.target.value })} placeholder="Period, e.g. FY2026" className="input" />
      <div className="flex gap-1">
        <button disabled={!f.title.trim()} onClick={() => { onAdd({ ...f, market_id: marketId }); setOpen(false); setF({ ...f, title: "", evidence: "", period: "" }); }} className="btn-primary">Add</button>
        <button onClick={() => setOpen(false)} className="btn-ghost">Cancel</button>
      </div>
    </div>
  );
}
