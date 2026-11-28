"use client";

// Visual KPI dashboard for the Overview. Plain HTML/CSS bars (no chart lib):
//  - Progress by market: checklist status, stacked (done / in progress / blocked / not started)
//  - Open actions by owner: by due bucket (overdue / next 14 days / later / no date)
//  - Market x workstream heatmap: % of checklist done (one-hue sequential)
//  - Workload: actions due per week for the next 8 weeks
// Colours: the dataviz reference status palette + single-hue blue ramp; text
// always in ink colours, never series colours; every chart has a legend and hover detail.
import Link from "next/link";
import { useMemo, useState } from "react";
import { addDays, differenceInCalendarDays, format, parseISO, startOfWeek } from "date-fns";
import { STREAMS, dueState } from "@/lib/format";
import type { Action, ChecklistItem, Market, Profile } from "@/lib/types";

const C = {
  good: "#0ca30c", critical: "#d03b3b", warning: "#fab219", progress: "#2a78d6", later: "#86b6ef",
  none: "#d6d5cf", grid: "#e1e0d9", ink: "#0b0b0b", ink2: "#52514e", muted: "#898781",
};
const SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95"];
const seq = (pct: number) => SEQ[Math.min(SEQ.length - 1, Math.round((pct / 100) * (SEQ.length - 1)))];

type Seg = { key: string; label: string; value: number; color: string };

function Tip({ tip }: { tip: { x: number; y: number; html: React.ReactNode } | null }) {
  if (!tip) return null;
  return (
    <div className="pointer-events-none fixed z-50 max-w-xs rounded-lg border border-gray-200 bg-white px-2.5 py-1.5 text-xs shadow-lg"
      style={{ left: tip.x + 12, top: tip.y + 12 }}>{tip.html}</div>
  );
}

function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="mb-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-[#52514e]">
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1">
          <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: i.color }} />{i.label}
        </span>
      ))}
    </div>
  );
}

// one horizontal stacked bar row; 2px gaps between segments, rounded ends
function StackRow({ label, href, segs, total, max, right, onTip }:
  { label: string; href?: string; segs: Seg[]; total: number; max: number; right: string;
    onTip: (e: React.MouseEvent | null, html?: React.ReactNode) => void }) {
  const width = max ? (total / max) * 100 : 0;
  const shown = segs.filter((s) => s.value > 0);
  const name = <span className="block truncate">{label}</span>;
  return (
    <div className="flex items-center gap-2 py-[3px] text-xs">
      <div className="w-36 shrink-0 text-[#52514e]">{href ? <Link href={href} className="hover:underline">{name}</Link> : name}</div>
      <div className="relative h-4 flex-1">
        <div className="flex h-full gap-[2px]" style={{ width: `${Math.max(width, total ? 2 : 0)}%` }}>
          {shown.map((s, i) => (
            <div key={s.key}
              onMouseMove={(e) => onTip(e, <><b>{label}</b><br />{s.label}: {s.value} ({total ? Math.round((s.value / total) * 100) : 0}%)</>)}
              onMouseLeave={() => onTip(null)}
              className="h-full cursor-default"
              style={{
                flexGrow: s.value, background: s.color,
                borderTopLeftRadius: i === 0 ? 4 : 0, borderBottomLeftRadius: i === 0 ? 4 : 0,
                borderTopRightRadius: i === shown.length - 1 ? 4 : 0, borderBottomRightRadius: i === shown.length - 1 ? 4 : 0,
              }} />
          ))}
        </div>
      </div>
      <div className="w-14 shrink-0 text-right tabular-nums text-[#0b0b0b]">{right}</div>
    </div>
  );
}

export default function Dashboard({ markets, actions, checklist, people }:
  { markets: Market[]; actions: Action[]; checklist: ChecklistItem[]; people: Profile[] }) {
  const [tip, setTip] = useState<{ x: number; y: number; html: React.ReactNode } | null>(null);
  const onTip = (e: React.MouseEvent | null, html?: React.ReactNode) => setTip(e ? { x: e.clientX, y: e.clientY, html } : null);
  const [view, setView] = useState<"chart" | "table">("chart");

  const shownMarkets = markets.filter((m) => m.confirmed && m.is_active);

  const progress = useMemo(() => shownMarkets.map((m) => {
    const items = checklist.filter((c) => c.market_id === m.id && c.status !== "na");
    const n = (s: string) => items.filter((c) => c.status === s).length;
    const segs: Seg[] = [
      { key: "done", label: "Done", value: n("done"), color: C.good },
      { key: "in_progress", label: "In progress", value: n("in_progress"), color: C.progress },
      { key: "blocked", label: "Blocked", value: n("blocked"), color: C.critical },
      { key: "not_started", label: "Not started", value: n("not_started"), color: C.none },
    ];
    return { m, segs, total: items.length, pct: items.length ? Math.round((n("done") / items.length) * 100) : 0 };
  }).sort((a, b) => b.pct - a.pct), [shownMarkets, checklist]);

  const byOwner = useMemo(() => {
    const open = actions.filter((a) => a.status !== "done" && a.status !== "cancelled");
    const keyOf = (a: Action) => a.assignee_id ?? `t:${a.assignee_text ?? "Unassigned"}`;
    const groups = new Map<string, Action[]>();
    for (const a of open) groups.set(keyOf(a), [...(groups.get(keyOf(a)) ?? []), a]);
    return [...groups.entries()].map(([k, list]) => {
      const p = people.find((x) => x.id === k);
      const label = p?.full_name ?? p?.email ?? k.replace(/^t:/, "");
      const n = (s: string) => list.filter((a) => dueState(a) === s).length;
      const segs: Seg[] = [
        { key: "overdue", label: "Overdue", value: n("overdue"), color: C.critical },
        { key: "soon", label: "Due in 14 days", value: n("soon"), color: C.warning },
        { key: "later", label: "Later", value: n("later"), color: C.later },
        { key: "none", label: "No date", value: n("none"), color: C.none },
      ];
      return { key: k, label, segs, total: list.length, href: p ? `/actions?owner=${p.id}` : undefined };
    }).sort((a, b) => b.total - a.total);
  }, [actions, people]);
  const maxOwner = Math.max(1, ...byOwner.map((o) => o.total));

  const heat = useMemo(() => shownMarkets.map((m) => ({
    m,
    cells: STREAMS.map((s) => {
      const items = checklist.filter((c) => c.market_id === m.id && c.stream === s.code && c.status !== "na");
      const done = items.filter((c) => c.status === "done").length;
      return { stream: s.label, total: items.length, done, pct: items.length ? Math.round((done / items.length) * 100) : -1,
        blocked: items.some((c) => c.status === "blocked") };
    }),
  })), [shownMarkets, checklist]);

  const weeks = useMemo(() => {
    const open = actions.filter((a) => a.status !== "done" && a.status !== "cancelled" && a.due_date);
    const start = startOfWeek(new Date(), { weekStartsOn: 1 });
    const overdue = open.filter((a) => dueState(a) === "overdue").length;
    const cols = Array.from({ length: 8 }, (_, i) => {
      const from = addDays(start, i * 7);
      const to = addDays(from, 6);
      const list = open.filter((a) => {
        const d = parseISO(a.due_date!);
        return differenceInCalendarDays(d, from) >= 0 && differenceInCalendarDays(to, d) >= 0 && dueState(a) !== "overdue";
      });
      return { label: format(from, "d MMM"), value: list.length };
    });
    return { overdue, cols, max: Math.max(1, overdue, ...cols.map((c) => c.value)) };
  }, [actions]);

  return (
    <section className="card p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-bold uppercase tracking-wide text-gray-600">Dashboard</h2>
        <div className="flex rounded-lg border border-gray-200 text-xs">
          <button onClick={() => setView("chart")} className={`px-2 py-1 ${view === "chart" ? "bg-gray-100 font-semibold" : ""}`}>Charts</button>
          <button onClick={() => setView("table")} className={`px-2 py-1 ${view === "table" ? "bg-gray-100 font-semibold" : ""}`}>Table</button>
        </div>
      </div>

      {view === "table" ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <table className="w-full text-xs">
            <thead><tr className="text-left text-[#898781]"><th>Market</th><th className="text-right">Done</th><th className="text-right">In progress</th><th className="text-right">Blocked</th><th className="text-right">Not started</th><th className="text-right">% done</th></tr></thead>
            <tbody className="divide-y divide-gray-100">{progress.map((r) => (
              <tr key={r.m.id}><td className="py-1">{r.m.name}</td>{r.segs.map((s) => <td key={s.key} className="text-right tabular-nums">{s.value}</td>)}<td className="text-right tabular-nums font-semibold">{r.pct}%</td></tr>
            ))}</tbody>
          </table>
          <table className="w-full text-xs">
            <thead><tr className="text-left text-[#898781]"><th>Owner</th><th className="text-right">Overdue</th><th className="text-right">≤14 days</th><th className="text-right">Later</th><th className="text-right">No date</th><th className="text-right">Total</th></tr></thead>
            <tbody className="divide-y divide-gray-100">{byOwner.map((r) => (
              <tr key={r.key}><td className="py-1">{r.label}</td>{r.segs.map((s) => <td key={s.key} className="text-right tabular-nums">{s.value}</td>)}<td className="text-right tabular-nums font-semibold">{r.total}</td></tr>
            ))}</tbody>
          </table>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <div>
            <h3 className="mb-1 text-xs font-semibold text-[#0b0b0b]">Progress by market <span className="font-normal text-[#898781]">· end-to-end checklist</span></h3>
            <Legend items={progress[0]?.segs.map((s) => ({ label: s.label, color: s.color })) ?? []} />
            {progress.map((r) => (
              <StackRow key={r.m.id} label={r.m.name} href={`/markets/${r.m.code}`} segs={r.segs} total={r.total}
                max={Math.max(...progress.map((x) => x.total), 1)} right={`${r.pct}%`} onTip={onTip} />
            ))}
          </div>

          <div>
            <h3 className="mb-1 text-xs font-semibold text-[#0b0b0b]">Open actions by owner</h3>
            <Legend items={byOwner[0]?.segs.map((s) => ({ label: s.label, color: s.color })) ?? []} />
            {byOwner.map((r) => (
              <StackRow key={r.key} label={r.label} href={r.href} segs={r.segs} total={r.total} max={maxOwner} right={String(r.total)} onTip={onTip} />
            ))}
          </div>

          <div className="overflow-x-auto">
            <h3 className="mb-1 text-xs font-semibold text-[#0b0b0b]">Workstreams by market <span className="font-normal text-[#898781]">· % of checklist done</span></h3>
            <div className="mb-2 flex items-center gap-1 text-[11px] text-[#52514e]">
              0%<span className="inline-flex h-2.5 w-24 overflow-hidden rounded-sm">{SEQ.map((c) => <span key={c} className="flex-1" style={{ background: c }} />)}</span>100%
              <span className="ml-3 inline-block h-2.5 w-2.5 rounded-sm border-2" style={{ borderColor: C.critical }} /> has a blocked item
            </div>
            <table className="text-[11px]">
              <thead><tr><th />{STREAMS.map((s) => <th key={s.code} className="px-1 pb-1 text-center font-normal text-[#898781]">{s.label.split(" ")[0].replace("Agreements","Agreem.").replace("Accounting","Acctg").replace("Statutory","Statut.").replace("Commercial","Comm.")}</th>)}</tr></thead>
              <tbody>{heat.map((row) => (
                <tr key={row.m.id}>
                  <td className="max-w-[8.5rem] truncate whitespace-nowrap pr-2 text-[#52514e]"><Link href={`/markets/${row.m.code}`} className="hover:underline">{row.m.name}</Link></td>
                  {row.cells.map((c) => (
                    <td key={c.stream} className="p-[1px]">
                      <div onMouseMove={(e) => onTip(e, <><b>{row.m.name} · {c.stream}</b><br />{c.total ? `${c.done} of ${c.total} done (${c.pct}%)` : "No items"}{c.blocked ? <><br /><span className="text-[#d03b3b]">Has a blocked item</span></> : null}</>)}
                        onMouseLeave={() => onTip(null)}
                        className="flex h-6 w-10 items-center justify-center rounded tabular-nums"
                        style={{
                          background: c.pct < 0 ? "#f3f3f1" : seq(c.pct),
                          color: c.pct >= 55 ? "#ffffff" : C.ink,
                          outline: c.blocked ? `2px solid ${C.critical}` : undefined, outlineOffset: -2,
                        }}>{c.pct < 0 ? "–" : `${c.pct}`}</div>
                    </td>
                  ))}
                </tr>
              ))}</tbody>
            </table>
          </div>

          <div>
            <h3 className="mb-1 text-xs font-semibold text-[#0b0b0b]">Workload <span className="font-normal text-[#898781]">· open actions due per week</span></h3>
            <Legend items={[{ label: "Overdue now", color: C.critical }, { label: "Due that week", color: C.progress }]} />
            <div className="flex h-40 items-end gap-2 border-b border-[#c3c2b7] pt-4">
              {[{ label: "Overdue", value: weeks.overdue, color: C.critical }, ...weeks.cols.map((c) => ({ ...c, color: C.progress }))].map((c) => (
                <div key={c.label} className="flex h-full flex-1 flex-col items-center justify-end"
                  onMouseMove={(e) => onTip(e, <><b>{c.label === "Overdue" ? "Overdue now" : `Week of ${c.label}`}</b><br />{c.value} action{c.value === 1 ? "" : "s"}</>)}
                  onMouseLeave={() => onTip(null)}>
                  <span className="mb-0.5 text-[10px] tabular-nums text-[#52514e]">{c.value || ""}</span>
                  <div className="w-full max-w-[28px] rounded-t" style={{ height: `${(c.value / weeks.max) * 100}%`, minHeight: c.value ? 2 : 0, background: c.color }} />
                </div>
              ))}
            </div>
            <div className="mt-1 flex gap-2">
              {["Overdue", ...weeks.cols.map((c) => c.label)].map((l) => <span key={l} className="flex-1 text-center text-[10px] text-[#898781]">{l}</span>)}
            </div>
          </div>
        </div>
      )}
      <Tip tip={tip} />
    </section>
  );
}
