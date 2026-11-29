"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { addMonths, endOfMonth, format, formatISO, parseISO, startOfMonth } from "date-fns";
import { useActions, useEvents, useMarkets } from "@/lib/hooks";
import { isOpen } from "@/lib/format";
import { Empty } from "@/components/ui";
import { CalendarSubscribe } from "@/components/CalendarSubscribe";

type Row = { date: string; title: string; market: string; kind: string; href?: string };

const KIND_CLS: Record<string, string> = {
  deadline: "bg-red-50 text-red-700", pnl_meeting: "bg-blue-50 text-blue-700", meeting: "bg-blue-50 text-blue-700",
  milestone: "bg-emerald-50 text-emerald-700", action: "bg-gray-100 text-gray-700", reminder: "bg-amber-50 text-amber-700",
};
const KIND_LABEL: Record<string, string> = {
  deadline: "Deadline", pnl_meeting: "P&L meeting", meeting: "Meeting", milestone: "Milestone", action: "Action due", reminder: "Reminder",
};

export default function CalendarPage() {
  const [start, setStart] = useState(startOfMonth(new Date()));
  const end = endOfMonth(addMonths(start, 2));
  const iso = (d: Date) => formatISO(d, { representation: "date" });
  const { data: events = [] } = useEvents(iso(start), iso(end));
  const { data: actions = [] } = useActions({ openOnly: true });
  const { data: markets = [] } = useMarkets();
  const [market, setMarket] = useState("");
  const [kind, setKind] = useState("");

  const rows = useMemo(() => {
    const name = (id: string | null) => markets.find((m) => m.id === id)?.name ?? "Group-wide";
    const out: Row[] = events.map((e) => ({ date: e.starts_on, title: e.title, market: name(e.market_id), kind: e.kind }));
    for (const a of actions) {
      if (!a.due_date || !isOpen(a) || a.due_date < iso(start) || a.due_date > iso(end)) continue;
      out.push({ date: a.due_date, title: a.title, market: name(a.market_id), kind: "action", href: `?action=${a.id}` });
    }
    return out
      .filter((r) => (!market || r.market === market) && (!kind || r.kind === kind))
      .sort((a, b) => a.date.localeCompare(b.date));
  }, [events, actions, markets, market, kind, start, end]);

  const months = useMemo(() => {
    const g = new Map<string, Row[]>();
    for (const r of rows) {
      const k = r.date.slice(0, 7);
      g.set(k, [...(g.get(k) ?? []), r]);
    }
    return [...g.entries()];
  }, [rows]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Calendar</h1>
          <p className="text-sm text-gray-500">Tax and statutory deadlines, monthly P&L meetings, fee dates and action due dates.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button onClick={() => setStart(addMonths(start, -1))} className="btn-ghost">←</button>
          <span className="self-center text-sm font-semibold">{format(start, "MMM yyyy")} – {format(end, "MMM yyyy")}</span>
          <button onClick={() => setStart(addMonths(start, 1))} className="btn-ghost">→</button>
          <select value={market} onChange={(e) => setMarket(e.target.value)} className="input w-auto">
            <option value="">All markets</option><option value="Group-wide">Group-wide</option>
            {markets.map((m) => <option key={m.id} value={m.name}>{m.name}</option>)}
          </select>
          <select value={kind} onChange={(e) => setKind(e.target.value)} className="input w-auto">
            <option value="">Everything</option>
            {Object.entries(KIND_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </div>
      </div>
      {months.length === 0 && <Empty>Nothing in this period.</Empty>}
      {months.map(([month, list]) => (
        <section key={month} className="card p-4">
          <h2 className="mb-2 text-sm font-bold uppercase tracking-wide text-gray-600">{format(parseISO(month + "-01"), "MMMM yyyy")}</h2>
          <ul className="divide-y divide-gray-100">
            {list.map((r, i) => (
              <li key={i} className="flex items-center gap-3 py-1.5 text-sm">
                <span className="w-20 shrink-0 tabular-nums text-gray-500">{format(parseISO(r.date), "EEE d")}</span>
                <span className={`w-24 shrink-0 rounded px-1.5 py-0.5 text-center text-[10px] font-semibold ${KIND_CLS[r.kind] ?? "bg-gray-100"}`}>{KIND_LABEL[r.kind] ?? r.kind}</span>
                {r.href ? <Link href={r.href} scroll={false} className="flex-1 truncate hover:underline">{r.title}</Link> : <span className="flex-1 truncate">{r.title}</span>}
                <span className="hidden text-xs text-gray-400 sm:inline">{r.market}</span>
              </li>
            ))}
          </ul>
        </section>
      ))}
      <p className="text-[11px] text-gray-400">Dates generated from the compliance calendar are marked to verify with the in-market adviser until confirmed.</p>
      <CalendarSubscribe />
    </div>
  );
}
