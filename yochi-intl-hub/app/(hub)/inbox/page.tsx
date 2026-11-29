"use client";

// Admin-only: actions the morning email scan proposes. Nothing reaches
// anyone until it is approved here.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { STREAMS, fmtDate } from "@/lib/format";
import { Empty, Section } from "@/components/ui";

type Proposal = {
  id: string; title: string; description: string | null; market_id: string | null; stream: string | null;
  suggested_assignee_id: string | null; suggested_due: string | null; priority: string; reason: string | null; status: string;
  email_items: { subject: string | null; from_name: string | null; from_address: string | null; received_at: string | null; web_link: string | null; summary: string | null } | null;
  triage: "resolved" | "current" | "unclear" | null; triage_note: string | null; triaged_at: string | null;
  evidence: { subject: string | null; web_link: string | null; received_at: string | null; from_name: string | null } | null;
};
const FLAG: Record<string, [string, string]> = {
  resolved: ["Looks already dealt with", "bg-green-50 text-green-800 border-green-200"],
  current: ["Still open", "bg-amber-50 text-amber-800 border-amber-200"],
  unclear: ["Unclear", "bg-gray-50 text-gray-700 border-gray-200"],
};
type Merged = { id: string; title: string; merged_into: string | null; action_id: string | null; merge_reason: string | null;
  email_items: { subject: string | null; from_name: string | null; from_address: string | null; received_at: string | null; web_link: string | null } | null;
  actions: { title: string } | null };

const post = async (body: object) => {
  const r = await fetch("/api/admin/proposals", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error ?? `Error ${r.status}`);
  return j;
};

export default function InboxPage() {
  const { data: me } = useMe();
  const { data: proposals = [], isLoading } = useQuery({
    queryKey: ["proposals"],
    enabled: me?.role === "admin",
    queryFn: async () => (await must(sb().from("proposals")
      .select("*, email_items:email_items!proposals_email_item_id_fkey(subject,from_name,from_address,received_at,web_link,summary,attachments), evidence:email_items!proposals_triage_email_id_fkey(subject,web_link,received_at,from_name)")
      .eq("status", "pending").order("created_at", { ascending: false }).limit(600))) as Proposal[],
  });
  const { data: resolved = [] } = useQuery({
    queryKey: ["proposals", "resolved"],
    enabled: me?.role === "admin",
    queryFn: async () => (await must(sb().from("proposals")
      .select("id,title,merged_into,action_id,merge_reason,triage_note, email_items:email_items!proposals_email_item_id_fkey(subject,from_name,from_address,received_at,web_link), actions(title)")
      .eq("status", "resolved").order("decided_at", { ascending: false }).limit(300))) as (Merged & { triage_note: string | null })[],
  });
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [market, setMarket] = useState("all");
  const [flag, setFlag] = useState("");
  const [age, setAge] = useState("");
  const [sel, setSel] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const shown = useMemo(() => proposals.filter((p) => {
    if (market !== "all" && (p.market_id ?? "group") !== market) return false;
    if (flag === "none" ? p.triage : flag && p.triage !== flag) return false;
    const d = p.email_items?.received_at;
    const old = !!d && Date.now() - Date.parse(d) > 30 * 86400_000;
    if (age === "history" && !old) return false;
    if (age === "recent" && old) return false;
    return true;
  }), [proposals, market, flag, age]);
  const count = (k: string | null) => proposals.filter((p) => p.triage === k).length;
  const toggle = (id: string) => setSel((cur) => { const n = new Set(cur); if (n.has(id)) n.delete(id); else n.add(id); return n; });
  const chosen = [...sel].filter((id) => shown.some((p) => p.id === id));
  async function run(label: string, body: object, done: (j: Record<string, number>) => string) {
    setBusy(label); setMsg(null);
    try { setMsg(done(await post(body))); setSel(new Set()); }
    catch (e) { setMsg(e instanceof Error ? e.message : String(e)); }
    setBusy(null); invalidate("proposals", "actions");
  }
  const { data: merged = [] } = useQuery({
    queryKey: ["proposals", "merged"],
    enabled: me?.role === "admin",
    queryFn: async () => (await must(sb().from("proposals")
      .select("id,title,merged_into,action_id,merge_reason, email_items:email_items!proposals_email_item_id_fkey(subject,from_name,from_address,received_at,web_link), actions(title)")
      .eq("status", "merged").order("created_at", { ascending: false }).limit(1000))) as Merged[],
  });
  const into = (id: string) => merged.filter((m) => m.merged_into === id);
  const intoTasks = merged.filter((m) => !m.merged_into && m.action_id);
  if (me && me.role !== "admin") return <Empty>Only admins can see the email inbox.</Empty>;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Email inbox</h1>
          <p className="text-sm text-gray-500">
            New international work found in peterm@ and finance@ email, checked every 5 minutes. Emails about an existing action are posted
            straight onto it as an update; new work waits here for you to approve, adjust or dismiss.
          </p>
        </div>
        <div className="flex flex-col items-end gap-2"><ScanNow /><FoldNow /></div>
      </div>
      <div className="card space-y-2 p-3 text-sm">
        <div className="flex flex-wrap items-center gap-2">
          <select value={market} onChange={(e) => setMarket(e.target.value)} className="input w-auto">
            <option value="all">All markets</option><option value="group">Group-wide</option>
            {markets.filter((m) => proposals.some((p) => p.market_id === m.id)).map((m) => <option key={m.id} value={m.id}>{m.name} ({proposals.filter((p) => p.market_id === m.id).length})</option>)}
          </select>
          <select value={flag} onChange={(e) => setFlag(e.target.value)} className="input w-auto">
            <option value="">Any check result</option>
            <option value="resolved">Looks already dealt with ({count("resolved")})</option>
            <option value="current">Still open ({count("current")})</option>
            <option value="unclear">Unclear ({count("unclear")})</option>
            <option value="none">Not checked yet ({count(null)})</option>
          </select>
          <select value={age} onChange={(e) => setAge(e.target.value)} className="input w-auto">
            <option value="">Any age</option><option value="history">Email over 30 days old</option><option value="recent">Last 30 days</option>
          </select>
          <button disabled={!!busy || !shown.some((p) => !p.triaged_at)} onClick={() => run("check", { op: "triage", ids: shown.filter((p) => !p.triaged_at).slice(0, 60).map((p) => p.id) },
            (j) => `Checked ${j.checked}: ${j.resolved} look already dealt with, ${j.current} still open, ${j.unclear} unclear`)} className="btn-ghost">
            {busy === "check" ? "Reading later emails…" : "Check if already dealt with"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1"><input type="checkbox" checked={shown.length > 0 && chosen.length === shown.length}
            onChange={(e) => setSel(e.target.checked ? new Set(shown.map((p) => p.id)) : new Set())} /> Select all {shown.length} shown</label>
          {chosen.length > 0 && <>
            <span className="text-gray-500">{chosen.length} selected:</span>
            <button disabled={!!busy} onClick={() => run("approve", { op: "bulk", ids: chosen, decision: "approve" }, (j) => `${j.tasks} tasks created`)} className="btn-primary py-0.5 text-xs">Approve as suggested</button>
            <button disabled={!!busy} onClick={() => run("resolved", { op: "bulk", ids: chosen, decision: "resolved" }, (j) => `${j.done} marked already dealt with`)} className="btn-ghost py-0.5 text-xs">Already dealt with</button>
            <button disabled={!!busy} onClick={() => run("dismiss", { op: "bulk", ids: chosen, decision: "dismiss" }, (j) => `${j.done} dismissed`)} className="btn-ghost py-0.5 text-xs">Dismiss</button>
          </>}
          {busy && busy !== "check" && <span className="text-gray-500">Working…</span>}
          {msg && <span className="text-gray-600">{msg}</span>}
        </div>
        <p className="text-[11px] text-gray-500">&ldquo;Already dealt with&rdquo; is not a Dismiss: the Hub learns what to stop proposing only from dismissals.</p>
      </div>
      <Section title={isLoading ? "Loading…" : `${shown.length} of ${proposals.length} waiting`}>
        {shown.length === 0 ? <Empty>Nothing waiting here.</Empty> : (
          <div className="space-y-3">{shown.map((p) => (
            <div key={p.id} className="flex gap-2">
              <input type="checkbox" checked={sel.has(p.id)} onChange={() => toggle(p.id)} className="mt-4" aria-label={`Select ${p.title}`} />
              <div className="min-w-0 flex-1"><ProposalCard p={p} repeats={into(p.id)} /></div>
            </div>
          ))}</div>
        )}
      </Section>
      {resolved.length > 0 && (
        <Section title={`${resolved.length} already dealt with`}>
          <p className="mb-2 text-xs text-gray-500">Later email showed this work was done, answered or dropped. Put one back if it is still open.</p>
          <ul className="space-y-1 text-sm">{resolved.map((m) => <MergedRow key={m.id} m={m} target={m.triage_note ?? "already dealt with"} plain />)}</ul>
        </Section>
      )}
      {intoTasks.length > 0 && (
        <Section title={`${intoTasks.length} folded into existing tasks`}>
          <p className="mb-2 text-xs text-gray-500">These proposals were already covered by a task, so their emails were added to that task&apos;s history. Put one back if it is really new work.</p>
          <ul className="space-y-1 text-sm">{intoTasks.map((m) => <MergedRow key={m.id} m={m} target={m.actions?.title ?? "a task"} />)}</ul>
        </Section>
      )}
    </div>
  );
}

function ScanNow() {
  const invalidate = useInvalidate();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const { data: last } = useQuery({
    queryKey: ["sync_log", "email"],
    queryFn: async () => (await must(sb().from("sync_log").select("started_at,ok,stats,error").like("job", "email%")
      .order("started_at", { ascending: false }).limit(1))) as { started_at: string; ok: boolean; stats: Record<string, number> | null; error: string | null }[],
  });
  async function go() {
    setBusy(true);
    setMsg(null);
    const r = await fetch("/api/admin/scan-email", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    const s = j.stats;
    setMsg(r.ok ? (s?.files ? `${s.files} new: ${s.updates} updates, ${s.suggestions} suggestions, ${s.ignored + s.skipped} not international` : "No new emails.") : j.error ?? `Error ${r.status}`);
    invalidate("proposals", "sync_log", "actions", "comments");
  }
  const l = last?.[0];
  return (
    <div className="text-right">
      <button onClick={go} disabled={busy} className="btn-ghost">{busy ? "Checking…" : "Check email now"}</button>
      <div className="mt-1 text-[11px] text-gray-500">
        {msg ?? (l ? `Last emails processed ${new Date(l.started_at).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}${l.ok ? "" : " (with errors)"}` : "No emails received yet: is the Power Automate flow on?")}
      </div>
    </div>
  );
}

// fold repeated proposals together (and into tasks that already cover them) - runs every morning too
function FoldNow() {
  const invalidate = useInvalidate();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  async function go() {
    setBusy(true); setMsg(null);
    try { const j = await post({ op: "merge" }); setMsg(j.into_proposal + j.into_task ? `Folded ${j.into_proposal} repeats, ${j.into_task} into existing tasks` : "No repeats found"); }
    catch (e) { setMsg(e instanceof Error ? e.message : String(e)); }
    setBusy(false); invalidate("proposals");
  }
  return (
    <div className="text-right">
      <button onClick={go} disabled={busy} className="btn-ghost">{busy ? "Looking for repeats…" : "Fold repeats"}</button>
      {msg && <div className="mt-1 text-[11px] text-gray-500">{msg}</div>}
    </div>
  );
}

function MergedRow({ m, target, plain }: { m: Merged; target: string; plain?: boolean }) {
  const invalidate = useInvalidate();
  const [busy, setBusy] = useState(false);
  const e = m.email_items;
  return (
    <li className="flex flex-wrap items-baseline gap-2 text-xs">
      <span className="min-w-0 flex-1">
        {e?.web_link ? <a href={e.web_link} target="_blank" rel="noreferrer" className="underline">{e.subject ?? m.title}</a> : e?.subject ?? m.title}
        <span className="text-gray-500"> · {e?.from_name ?? e?.from_address} · {fmtDate(e?.received_at?.slice(0, 10))} · {plain ? target : <>into &ldquo;{target}&rdquo;</>}</span>
      </span>
      <button disabled={busy} onClick={async () => { setBusy(true); try { await post({ op: "unmerge", id: m.id }); } finally { setBusy(false); invalidate("proposals", "actions"); } }}
        className="text-brand-700 underline">Put back</button>
    </li>
  );
}

function ProposalCard({ p, repeats }: { p: Proposal; repeats: Merged[] }) {
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const [f, setF] = useState(p);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);

  async function decide(approve: boolean) {
    setBusy(true);
    try {
      let action_id: string | null = null;
      if (approve) {
        const a = await must(sb().from("actions").insert({
          title: f.title, description: [f.description, f.email_items?.summary && `From email: ${f.email_items.summary}`].filter(Boolean).join("\n\n"),
          market_id: f.market_id, stream: f.stream, assignee_id: f.suggested_assignee_id, due_date: f.suggested_due,
          priority: f.priority, source: "email", source_ref: f.email_items?.web_link ?? null,
          requested_by: f.email_items?.from_name ?? null,
        }).select("id").single()) as { id: string };
        action_id = a.id;
        // the email's attachments follow it onto the new action
        const atts = (f.email_items as { attachments?: { document_id: string }[] } | null)?.attachments ?? [];
        for (const d of atts) await sb().from("document_links").insert({ document_id: d.document_id, action_id: a.id });
      }
      await must(sb().from("proposals").update({
        status: approve ? "approved" : "dismissed", action_id, decided_by: me?.id, decided_at: new Date().toISOString(),
      }).eq("id", p.id));
      // the emails folded into this proposal follow it onto the new task
      if (action_id && repeats.length) await post({ op: "follow", id: p.id, action_id });
      await invalidate("proposals", "actions");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-lg border border-gray-200 p-3">
      {p.email_items && (
        <div className="mb-2 text-[11px] text-gray-500">
          {p.email_items.from_name ?? p.email_items.from_address} · {fmtDate(p.email_items.received_at?.slice(0, 10))} ·{" "}
          {p.email_items.web_link ? <a href={p.email_items.web_link} target="_blank" rel="noreferrer" className="underline">{p.email_items.subject}</a> : p.email_items.subject}
        </div>
      )}
      <input value={f.title} onChange={(e) => setF({ ...f, title: e.target.value })} className="input mb-2 font-semibold" />
      {f.reason && <p className="mb-2 text-xs text-gray-600">Why: {f.reason}</p>}
      {p.triage && (
        <p className={`mb-2 rounded border px-2 py-1 text-xs ${FLAG[p.triage][1]}`}>
          <b>{FLAG[p.triage][0]}:</b> {p.triage_note}
          {p.evidence && <> (<a href={p.evidence.web_link ?? undefined} target="_blank" rel="noreferrer" className="underline">{p.evidence.from_name ?? "email"}, {fmtDate(p.evidence.received_at?.slice(0, 10))}</a>)</>}
        </p>
      )}
      {repeats.length > 0 && (
        <div className="mb-2 text-xs">
          <button onClick={() => setOpen(!open)} className="font-medium text-brand-700 underline">Raised in {repeats.length + 1} emails</button>
          {open && <ul className="mt-1 space-y-1 border-l-2 border-gray-200 pl-2">{repeats.map((m) => <MergedRow key={m.id} m={m} target={p.title} />)}</ul>}
        </div>
      )}
      <div className="grid gap-2 md:grid-cols-5">
        <select value={f.market_id ?? ""} onChange={(e) => setF({ ...f, market_id: e.target.value || null })} className="input">
          <option value="">Group-wide</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
        <select value={f.stream ?? ""} onChange={(e) => setF({ ...f, stream: e.target.value || null })} className="input">
          <option value="">General</option>{STREAMS.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
        </select>
        <select value={f.suggested_assignee_id ?? ""} onChange={(e) => setF({ ...f, suggested_assignee_id: e.target.value || null })} className="input">
          <option value="">Unassigned</option>{people.map((x) => <option key={x.id} value={x.id}>{x.full_name ?? x.email}</option>)}
        </select>
        <input type="date" value={f.suggested_due ?? ""} onChange={(e) => setF({ ...f, suggested_due: e.target.value || null })} className="input" />
        <div className="flex gap-2">
          <button disabled={busy} onClick={() => decide(true)} className="btn-primary flex-1 justify-center">Approve</button>
          <button disabled={busy} onClick={() => decide(false)} className="btn-ghost">Dismiss</button>
        </div>
      </div>
    </div>
  );
}
