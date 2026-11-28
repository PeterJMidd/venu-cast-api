"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { addDays, formatISO } from "date-fns";
import { useActions, useChecklist, useEvents, useIssues, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { STAGES, dueState, fmtDate, isOpen } from "@/lib/format";
import ActionList from "@/components/ActionList";
import NewActionModal from "@/components/NewActionModal";
import Dashboard from "@/components/Dashboard";
import MoneyOwed from "@/components/MoneyOwed";
import { useDecisions } from "@/lib/decisions";
import { Empty, Kpi, Progress, Rag, Section } from "@/components/ui";

const BOARD = ["pipeline", "negotiating", "due_diligence", "signed", "setting_up", "trading"] as const;

export default function Overview() {
  const { data: markets = [] } = useMarkets();
  const { data: actions = [] } = useActions({ openOnly: true });
  const { data: checklist = [] } = useChecklist();
  const { data: issues = [] } = useIssues();
  const { data: people = [] } = useProfiles();
  const todayIso = formatISO(new Date(), { representation: "date" });
  const { data: events = [] } = useEvents(todayIso, formatISO(addDays(new Date(), 30), { representation: "date" }));
  const [showNew, setShowNew] = useState(false);
  const { data: me } = useMe();
  const { data: decisions = [] } = useDecisions(me?.role === "admin");
  // past filing deadlines not yet marked filed (they have no task, so "Overdue" alone missed them)
  const { data: lateFilings = 0 } = useQuery({
    queryKey: ["compliance_events", "late_count", todayIso],
    queryFn: async () => (await sb().from("events").select("id", { count: "exact", head: true }).eq("kind", "deadline")
      .in("status", ["open", "in_progress"]).lt("starts_on", todayIso)).count ?? 0,
  });

  const overdue = actions.filter((a) => dueState(a) === "overdue");
  const soon = actions.filter((a) => dueState(a) === "soon");
  const janine = actions.filter((a) => isOpen(a) && /janine|\bJ\b/i.test(a.requested_by ?? ""));
  const openIssues = issues.filter((i) => i.status !== "resolved");
  const bigIssues = openIssues.filter((i) => i.severity === "high" || i.severity === "critical");

  const perMarket = useMemo(() => {
    const m = new Map<string, { done: number; total: number; blocked: number; open: number; late: number; issues: number }>();
    for (const mk of markets) m.set(mk.id, { done: 0, total: 0, blocked: 0, open: 0, late: 0, issues: 0 });
    for (const c of checklist) {
      const s = m.get(c.market_id);
      if (!s || c.status === "na") continue;
      s.total++;
      if (c.status === "done") s.done++;
      if (c.status === "blocked") s.blocked++;
    }
    for (const a of actions) {
      const s = a.market_id ? m.get(a.market_id) : null;
      if (!s) continue;
      s.open++;
      if (dueState(a) === "overdue") s.late++;
    }
    for (const i of openIssues) {
      const s = i.market_id ? m.get(i.market_id) : null;
      if (s) s.issues++;
    }
    return m;
  }, [markets, checklist, actions, openIssues]);

  // child markets (SEA countries, US states) show inside their parent's column too
  const tiles = markets.filter((m) => m.confirmed);
  const suggested = markets.filter((m) => !m.confirmed);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">International overview</h1>
          <p className="text-sm text-gray-500">Every market, what needs to happen, who is doing it and what is late.</p>
        </div>
        <button onClick={() => setShowNew(true)} className="btn-primary">+ New action</button>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Kpi label="Overdue tasks" value={overdue.length} tone={overdue.length ? "red" : "green"} href="/actions?due=overdue" />
        <Kpi label="Overdue filings" value={lateFilings} tone={lateFilings ? "red" : "green"} href="/registers#filings" />
        <Kpi label="Due in 14 days" value={soon.length} tone={soon.length ? "amber" : "default"} href="/actions?due=soon" />
        <Kpi label="Asked by Janine" value={janine.length} href="/actions?requested=janine" />
        <Kpi label="High issues" value={bigIssues.length} tone={bigIssues.length ? "red" : "green"} href="/issues" />
        <Kpi label="Open actions" value={actions.length} href="/actions" />
      </div>

      {me?.role === "admin" && decisions.length > 0 && (
        <Link href="/decisions" className="card flex flex-wrap items-center gap-3 border-red-200 bg-red-50/50 p-3 text-sm hover:border-red-300">
          <span className="text-lg font-bold text-red-700">{decisions.length}</span>
          <span>decisions waiting{decisions.filter((d) => d.type === "urgent").length > 0 && <>, including <b>{decisions.filter((d) => d.type === "urgent").length} urgent problems</b></>}: {[...new Set(decisions.map((d) => d.group))].slice(0, 4).join(", ")}.</span>
          <span className="ml-auto font-semibold text-brand-700 underline">Work through them</span>
        </Link>
      )}

      {suggested.length > 0 && (
        <div className="card border-amber-300 bg-amber-50 p-3 text-sm">
          New markets spotted in email, waiting for confirmation: {suggested.map((m) => m.name).join(", ")}.{" "}
          <Link href="/admin" className="font-semibold underline">Review</Link>
        </div>
      )}

      <Dashboard markets={markets} actions={actions} checklist={checklist} people={people} />

      <Section title="Money to collect">
        <MoneyOwed />
      </Section>

      <Section title="Markets by stage">
        <div className="grid gap-3 md:grid-cols-3 xl:grid-cols-6">
          {BOARD.map((stage) => {
            const list = tiles.filter((m) => m.stage === stage);
            return (
              <div key={stage} className="rounded-lg bg-gray-50 p-2">
                <div className="mb-2 flex items-center justify-between px-1 text-xs font-bold uppercase tracking-wide text-gray-500">
                  {STAGES.find((s) => s.code === stage)?.label}
                  <span className="rounded-full bg-white px-1.5 text-[10px]">{list.length}</span>
                </div>
                <div className="space-y-2">
                  {list.map((m) => {
                    const s = perMarket.get(m.id)!;
                    return (
                      <Link key={m.id} href={`/markets/${m.code}`} className="block rounded-lg border border-gray-200 bg-white p-2.5 hover:border-brand-500">
                        <div className="flex items-center gap-2">
                          <Rag rag={s.late > 0 || s.blocked > 0 ? (m.rag === "red" ? "red" : "amber") : m.rag} />
                          <span className="truncate text-sm font-semibold">{m.name}</span>
                        </div>
                        {m.partner_name && <div className="mt-0.5 truncate text-[11px] text-gray-500">{m.partner_name}</div>}
                        <div className="mt-2"><Progress done={s.done} total={s.total} /></div>
                        <div className="mt-1.5 flex gap-2 text-[11px] text-gray-500">
                          <span>{s.open} open</span>
                          {s.late > 0 && <span className="font-semibold text-red-600">{s.late} late</span>}
                          {s.issues > 0 && <span className="text-amber-700">{s.issues} issue{s.issues > 1 ? "s" : ""}</span>}
                        </div>
                        {m.next_milestone && <div className="mt-1 truncate text-[11px] text-gray-600">Next: {m.next_milestone}</div>}
                      </Link>
                    );
                  })}
                  {list.length === 0 && <div className="px-1 text-[11px] text-gray-400">None</div>}
                </div>
              </div>
            );
          })}
        </div>
      </Section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Section title={`Overdue (${overdue.length})`}>
          <ActionList actions={overdue.slice(0, 15)} empty="Nothing overdue." />
          {overdue.length > 15 && <Link href="/actions?due=overdue" className="mt-2 block text-xs text-brand-600">See all {overdue.length}</Link>}
        </Section>
        <Section title={`Due in the next 14 days (${soon.length})`}>
          <ActionList actions={soon.slice(0, 15)} empty="Nothing due in the next two weeks." />
        </Section>
        <Section title="Coming up (30 days)" action={<Link href="/calendar" className="text-xs text-brand-600">Calendar</Link>}>
          {events.length === 0 ? <Empty>No calendar items in the next 30 days.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {events.slice(0, 15).map((e) => (
                <li key={e.id} className="flex items-center gap-3 py-1.5 text-sm">
                  <span className="w-16 shrink-0 text-xs tabular-nums text-gray-500">{fmtDate(e.starts_on)}</span>
                  <span className="flex-1 truncate">{e.title}</span>
                  <span className="text-[11px] text-gray-400">{markets.find((m) => m.id === e.market_id)?.code ?? "Group"}</span>
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title={`Open issues (${openIssues.length})`} action={<Link href="/issues" className="text-xs text-brand-600">Issues log</Link>}>
          {openIssues.length === 0 ? <Empty>No open issues.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {openIssues.slice(0, 10).map((i) => (
                <li key={i.id} className="flex items-center gap-2 py-1.5 text-sm">
                  <span className={`w-16 shrink-0 text-[11px] font-semibold uppercase ${i.severity === "high" || i.severity === "critical" ? "text-red-600" : "text-amber-700"}`}>{i.severity}</span>
                  <span className="flex-1 truncate">{i.title}</span>
                  <span className="text-[11px] text-gray-400">{markets.find((m) => m.id === i.market_id)?.code ?? "Group"}</span>
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>
      {showNew && <NewActionModal onClose={() => setShowNew(false)} />}
    </div>
  );
}
