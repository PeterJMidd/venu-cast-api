"use client";

import Link from "next/link";
import MoneyOwed from "@/components/MoneyOwed";
import { useParams } from "next/navigation";
import { useMemo, useState } from "react";
import { addDays, formatISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import {
  must, useActions, useChecklist, useContacts, useDocs, useEvents, useFees, useInvalidate, useIssues, useMarkets, useMe, useProfiles,
} from "@/lib/hooks";
import { STAGES, STREAMS, dueState, fmtDate, sharepointUrl, stageLabel } from "@/lib/format";
import type { ChecklistItem, Market } from "@/lib/types";
import ActionList from "@/components/ActionList";
import DocLink from "@/components/DocLink";
import Stores from "@/components/Stores";
import PrintButton from "@/components/PrintButton";
import Timeline from "@/components/Timeline";
import NewActionModal from "@/components/NewActionModal";
import { Empty, Pill, Progress, Rag, Section } from "@/components/ui";

export default function MarketPage() {
  const { code } = useParams<{ code: string }>();
  const { data: markets = [], isLoading } = useMarkets();
  const market = markets.find((m) => m.code === decodeURIComponent(code));
  if (isLoading) return <p className="text-sm text-gray-400">Loading…</p>;
  if (!market) return <Empty>Market not found, or you do not have access to it.</Empty>;
  return <MarketView market={market} children_={markets.filter((m) => m.parent_id === market.id)} parent={markets.find((m) => m.id === market.parent_id)} />;
}

function MarketView({ market, children_, parent }: { market: Market; children_: Market[]; parent?: Market }) {
  const { data: me } = useMe();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const { data: actions = [] } = useActions({ marketId: market.id });
  const { data: checklist = [] } = useChecklist(market.id);
  const { data: issues = [] } = useIssues(market.id);
  const { data: docs = [] } = useDocs(market.id);
  const { data: fees = [] } = useFees(market.id);
  const { data: contacts = [] } = useContacts();
  const { data: events = [] } = useEvents(
    formatISO(addDays(new Date(), -7), { representation: "date" }),
    formatISO(addDays(new Date(), 120), { representation: "date" }), market.id);
  const [showNew, setShowNew] = useState(false);
  const [showDone, setShowDone] = useState(false);
  const [editing, setEditing] = useState(false);

  const open = actions.filter((a) => a.status !== "done" && a.status !== "cancelled");
  const late = open.filter((a) => dueState(a) === "overdue");
  const mine = contacts.filter((c) => c.contact_markets?.some((x) => x.market_id === market.id));
  const counted = checklist.filter((c) => c.status !== "na");

  return (
    <div className="space-y-6">
      <div className="text-xs text-gray-500">
        <Link href="/" className="hover:underline">Overview</Link>
        {parent && <> / <Link href={`/markets/${parent.code}`} className="hover:underline">{parent.name}</Link></>}
      </div>
      <div className="card p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Rag rag={market.rag} className="h-3 w-3" />
              <h1 className="text-2xl font-bold">{market.name}</h1>
              <span className="rounded-full bg-brand-50 px-2 py-0.5 text-xs font-semibold text-brand-700">{stageLabel(market.stage)}</span>
            </div>
            <div className="mt-1 text-sm text-gray-500">
              {[market.structure, market.partner_name, market.entities, market.yochi_share != null ? `Yo-Chi share ${market.yochi_share}%` : null, market.currency]
                .filter(Boolean).join(" · ")}
            </div>
          </div>
          <div className="flex gap-2">
            <PrintButton />
            {market.sharepoint_folder && (
              <a href={sharepointUrl(market.sharepoint_folder)!} target="_blank" rel="noreferrer" className="btn-ghost">SharePoint folder ↗</a>
            )}
            {canEdit && <button onClick={() => setEditing(!editing)} className="btn-ghost">{editing ? "Close" : "Edit status"}</button>}
            {canEdit && <button onClick={() => setShowNew(true)} className="btn-primary">+ Action</button>}
          </div>
        </div>
        {editing ? <MarketEditor market={market} onDone={() => setEditing(false)} /> : (
          <>
            {market.summary && <p className="mt-3 max-w-4xl text-sm leading-relaxed text-gray-700">{market.summary}</p>}
            {market.next_milestone && (
              <p className="mt-2 text-sm"><span className="font-semibold">Next milestone:</span> {market.next_milestone}
                {market.next_milestone_date && ` — ${fmtDate(market.next_milestone_date)}`}</p>
            )}
          </>
        )}
        <div className="mt-4 grid grid-cols-2 gap-4 text-sm md:grid-cols-4">
          <div><div className="label">Checklist</div><Progress done={counted.filter((c) => c.status === "done").length} total={counted.length} /></div>
          <div><div className="label">Open actions</div><span className="font-bold">{open.length}</span></div>
          <div><div className="label">Overdue</div><span className={`font-bold ${late.length ? "text-red-600" : ""}`}>{late.length}</span></div>
          <div><div className="label">Open issues</div><span className="font-bold">{issues.filter((i) => i.status !== "resolved").length}</span></div>
        </div>
        {children_.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {children_.map((c) => (
              <Link key={c.id} href={`/markets/${c.code}`} className="flex items-center gap-1.5 rounded-full border border-gray-200 px-3 py-1 text-xs hover:border-brand-500">
                <Rag rag={c.rag} /> {c.name} <span className="text-gray-400">· {stageLabel(c.stage)}</span>
              </Link>
            ))}
          </div>
        )}
      </div>

      <Section title="Stores">
        <Stores marketIds={[market.id, ...children_.map((c) => c.id)]} primaryMarketId={market.id} />
      </Section>

      <Section title="End-to-end checklist">
        <Checklist items={checklist} canEdit={canEdit} />
      </Section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title={`Actions (${open.length} open)`}
          action={<button onClick={() => setShowDone(!showDone)} className="text-xs text-brand-600">{showDone ? "Hide done" : "Show done"}</button>}>
          <ActionList actions={showDone ? actions : open} showMarket={false} empty="No open actions." />
        </Section>
        <Section title="Coming up">
          {events.length === 0 ? <Empty>No dates in the next four months.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {events.map((e) => (
                <li key={e.id} className="flex gap-3 py-1.5 text-sm">
                  <span className="w-16 shrink-0 text-xs tabular-nums text-gray-500">{fmtDate(e.starts_on)}</span>
                  <span className="flex-1">{e.title}</span>
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title="Issues" action={<Link href="/issues" className="text-xs text-brand-600">Issues log</Link>}>
          {issues.length === 0 ? <Empty>No issues logged.</Empty> : (
            <ul className="space-y-2">
              {issues.map((i) => (
                <li key={i.id} className="rounded-lg border border-gray-100 p-2 text-sm">
                  <div className="flex items-center gap-2"><Pill status={i.status} /><span className="text-[11px] font-semibold uppercase text-gray-500">{i.severity}</span></div>
                  <div className="mt-1 font-medium">{i.title}</div>
                  {i.description && <div className="text-xs text-gray-500">{i.description}</div>}
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title="Money to collect">
          <MoneyOwed marketId={market.id} />
        </Section>
        <Section title="Agreement fees" action={<span className="text-[11px] text-gray-400">checked monthly vs invoices</span>}>
          {fees.length === 0 ? <Empty>No fee terms captured yet.</Empty> : (
            <table className="w-full text-sm">
              <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Fee</th><th>Terms</th><th>Due</th><th /></tr></thead>
              <tbody className="divide-y divide-gray-100">
                {fees.map((f) => (
                  <tr key={f.id}>
                    <td className="py-1.5 capitalize">{f.fee_type.replace("_", " ")}</td>
                    <td>{f.rate_pct != null ? `${f.rate_pct}% of ${f.basis}` : `${f.currency} ${f.amount?.toLocaleString()} ${f.basis ?? ""}`}</td>
                    <td className="text-xs text-gray-500">{f.due_rule ?? f.frequency}</td>
                    <td className="text-[11px]">{f.verified ? <span className="text-emerald-600">verified</span> : <span className="text-amber-600">to verify</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Section>
        <Section title="Documents" action={<Link href={`/documents?market=${market.code}`} className="text-xs text-brand-600">All documents</Link>}>
          {docs.length === 0 ? <Empty>No documents yet.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {docs.slice(0, 12).map((d) => (
                <li key={d.id} className="flex items-center gap-2 py-1.5 text-sm">
                  <span className="w-20 shrink-0 text-[11px] uppercase text-gray-400">{d.doc_type.replace("_", " ")}</span>
                  <DocLink doc={d} />
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title="People & advisers" action={<Link href="/contacts" className="text-xs text-brand-600">Contacts</Link>}>
          {mine.length === 0 ? <Empty>No contacts linked to this market yet.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {mine.map((c) => (
                <li key={c.id} className="py-1.5 text-sm">
                  <span className="font-medium">{c.full_name}</span>
                  <span className="text-gray-500"> · {[c.organisation, c.role_title].filter(Boolean).join(", ")}</span>
                  {c.email && <a href={`mailto:${c.email}`} className="ml-2 text-xs text-brand-600">{c.email}</a>}
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>
      <Section title="History">
        <Timeline marketId={market.id} />
      </Section>
      {showNew && <NewActionModal marketId={market.id} onClose={() => setShowNew(false)} />}
    </div>
  );
}

function Checklist({ items, canEdit }: { items: ChecklistItem[]; canEdit: boolean }) {
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const [openStream, setOpenStream] = useState<string | null>(null);
  const byStream = useMemo(() => STREAMS.map((s) => ({ ...s, items: items.filter((i) => i.stream === s.code) })), [items]);

  async function update(id: string, patch: Partial<ChecklistItem>) {
    await must(sb().from("checklist_items").update(patch).eq("id", id));
    await invalidate("checklist");
  }

  if (!items.length) return <Empty>No checklist yet.</Empty>;
  return (
    <div className="space-y-2">
      {byStream.map((s) => {
        const counted = s.items.filter((i) => i.status !== "na");
        const done = counted.filter((i) => i.status === "done").length;
        const blocked = s.items.some((i) => i.status === "blocked");
        const isOpen = openStream === s.code;
        return (
          <div key={s.code} className="rounded-lg border border-gray-100">
            <button onClick={() => setOpenStream(isOpen ? null : s.code)} className="flex w-full items-center gap-3 px-3 py-2 text-left hover:bg-gray-50">
              <span className="w-44 shrink-0 text-sm font-semibold">{s.label}</span>
              <div className="flex-1"><Progress done={done} total={counted.length} /></div>
              <span className="w-16 text-right text-[11px] text-gray-500">{done}/{counted.length}</span>
              {blocked && <span className="text-[11px] font-semibold text-red-600">blocked</span>}
              <span className="text-gray-400">{isOpen ? "▾" : "▸"}</span>
            </button>
            {isOpen && (
              <ul className="divide-y divide-gray-50 border-t border-gray-100">
                {s.items.map((i) => (
                  <li key={i.id} className="grid grid-cols-12 items-center gap-2 px-3 py-2 text-sm">
                    <div className="col-span-12 md:col-span-5">
                      <div className={i.status === "done" ? "text-gray-400 line-through" : ""}>{i.title}</div>
                      {i.guidance && <div className="text-[11px] text-gray-400">{i.guidance}</div>}
                      {i.notes && <div className="text-[11px] text-amber-700">{i.notes}</div>}
                      <span className="print-only text-[11px] text-gray-600">Status: {i.status.replace("_", " ")}{i.due_date ? ` · due ${i.due_date}` : ""}</span>
                    </div>
                    <select disabled={!canEdit} value={i.status} onChange={(e) => update(i.id, { status: e.target.value as ChecklistItem["status"] })}
                      className="input col-span-4 py-1 text-xs md:col-span-2">
                      <option value="not_started">Not started</option><option value="in_progress">In progress</option>
                      <option value="blocked">Blocked</option><option value="done">Done</option><option value="na">N/A</option>
                    </select>
                    <select disabled={!canEdit} value={i.owner_id ?? ""} onChange={(e) => update(i.id, { owner_id: e.target.value || null })}
                      className="input col-span-4 py-1 text-xs md:col-span-3">
                      <option value="">{i.owner_text ?? "Owner…"}</option>
                      {people.filter((p) => p.is_active).map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
                    </select>
                    <input disabled={!canEdit} type="date" value={i.due_date ?? ""} onChange={(e) => update(i.id, { due_date: e.target.value || null })}
                      className="input col-span-4 py-1 text-xs md:col-span-2" />
                  </li>
                ))}
              </ul>
            )}
          </div>
        );
      })}
    </div>
  );
}

function MarketEditor({ market, onDone }: { market: Market; onDone: () => void }) {
  const invalidate = useInvalidate();
  const [m, setM] = useState(market);
  const [err, setErr] = useState<string | null>(null);
  async function save() {
    try {
      await must(sb().from("markets").update({
        stage: m.stage, rag: m.rag, summary: m.summary, next_milestone: m.next_milestone,
        next_milestone_date: m.next_milestone_date, partner_name: m.partner_name,
      }).eq("id", m.id));
      await invalidate("markets");
      onDone();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }
  return (
    <div className="mt-4 grid gap-3 md:grid-cols-4">
      <label><span className="label">Stage</span>
        <select value={m.stage} onChange={(e) => setM({ ...m, stage: e.target.value as Market["stage"] })} className="input">
          {STAGES.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
        </select></label>
      <label><span className="label">Overall status</span>
        <select value={m.rag} onChange={(e) => setM({ ...m, rag: e.target.value as Market["rag"] })} className="input">
          <option value="green">Green - on track</option><option value="amber">Amber - watch</option><option value="red">Red - needs help</option>
        </select></label>
      <label><span className="label">Partner</span>
        <input value={m.partner_name ?? ""} onChange={(e) => setM({ ...m, partner_name: e.target.value })} className="input" /></label>
      <label><span className="label">Next milestone date</span>
        <input type="date" value={m.next_milestone_date ?? ""} onChange={(e) => setM({ ...m, next_milestone_date: e.target.value || null })} className="input" /></label>
      <label className="md:col-span-4"><span className="label">Next milestone</span>
        <input value={m.next_milestone ?? ""} onChange={(e) => setM({ ...m, next_milestone: e.target.value })} className="input" /></label>
      <label className="md:col-span-4"><span className="label">Status summary</span>
        <textarea rows={3} value={m.summary ?? ""} onChange={(e) => setM({ ...m, summary: e.target.value })} className="input" /></label>
      <div className="flex items-center gap-2 md:col-span-4">
        <button onClick={save} className="btn-primary">Save</button>
        {err && <span className="text-sm text-red-600">{err}</span>}
      </div>
    </div>
  );
}
