"use client";

// Workload: open tasks per person by the week they fall due, against each person's weekly capacity.
// When someone's next three weeks run over, the Hub proposes moves (to a teammate with room, or a later date for
// work that isn't a compliance deadline) in Decisions - nothing moves until a person accepts.
import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { addDays, format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe, useProfiles } from "@/lib/hooks";
import { loadGrid, overBy, weekStart } from "@/lib/workload";
import { Empty, Section } from "@/components/ui";
import { selectAll } from "@/lib/pages";

type T = { id: string; title: string; assignee_id: string | null; assignee_text: string | null; due_date: string | null; risk: string | null };
const WEEKS = 6;

export default function WorkloadPage() {
  const { data: me } = useMe();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const { data: tasks = [], isLoading } = useQuery({
    queryKey: ["actions", "workload"],
    queryFn: async () => (await selectAll((a, b) => sb().from("actions").select("id,title,assignee_id,assignee_text,due_date,risk").not("status", "in", "(done,cancelled)").order("id").range(a, b))) as T[],
  });
  const { data: moves = [] } = useQuery({
    queryKey: ["hygiene_findings", "workload"],
    enabled: me?.role === "admin",
    queryFn: async () => (await must(sb().from("hygiene_findings").select("id,kind").eq("status", "pending").in("kind", ["move_owner", "move_date", "no_owner"]))) as { id: string; kind: string }[],
  });
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const grid = useMemo(() => loadGrid(tasks, today, WEEKS), [tasks, today]);
  const w0 = parseISO(weekStart(today));
  const team = people.filter((p) => (p as { weekly_capacity?: number | null }).weekly_capacity != null) as (typeof people[number] & { weekly_capacity: number })[];
  const others = people.filter((p) => !team.includes(p as never) && grid.get(p.id));
  const placeholders = useMemo(() => {
    const m = new Map<string, number>();
    for (const t of tasks) if (!t.assignee_id) m.set(t.assignee_text ?? "Unassigned", (m.get(t.assignee_text ?? "Unassigned") ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [tasks]);

  async function post(body: object) {
    const r = await fetch("/api/admin/workload", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error ?? `Error ${r.status}`);
    return j;
  }
  async function propose() {
    setBusy(true); setMsg(null);
    try { const j = await post({ op: "propose" }); setMsg(j.proposed ? `${j.proposed} suggestion${j.proposed === 1 ? "" : "s"} added to Decisions` : j.overloaded?.length ? "No safe moves found" : "Nobody is over capacity"); }
    catch (e) { setMsg(e instanceof Error ? e.message : String(e)); }
    setBusy(false); invalidate("hygiene_findings", "decisions");
  }
  async function setCap(id: string, value: string) {
    await post({ op: "capacity", id, value }).catch((e) => setMsg(String(e)));
    invalidate("profiles");
  }

  const cell = (n: number, cap: number | null) => {
    const tone = cap == null || n === 0 ? "text-gray-500" : n > cap ? "bg-red-50 font-semibold text-red-700" : n === cap ? "bg-amber-50 text-amber-800" : "text-gray-800";
    return <td className={`px-2 py-1 text-center ${tone}`}>{n || "·"}</td>;
  };
  const Row = ({ id, name, cap, admin }: { id: string; name: string; cap: number | null; admin: boolean }) => {
    const r = grid.get(id);
    if (!r) return null;
    const over = cap != null ? overBy(r, cap) : 0;
    return (
      <tr className="border-t border-gray-100">
        <td className="py-1 pr-2">
          {id === "none" ? name : <Link href={`/actions?owner=${id}`} className="text-brand-700 underline">{name}</Link>}
          {over > 0 && <span className="ml-1 rounded bg-red-100 px-1 text-[10px] font-semibold text-red-700">{over} over</span>}
        </td>
        <td className="px-2 py-1 text-center">
          {admin && cap != null ? <input type="number" min={0} max={50} defaultValue={cap} onBlur={(e) => e.target.value !== String(cap) && setCap(id, e.target.value)} className="input w-14 py-0 text-center text-xs" aria-label={`Weekly capacity for ${name}`} /> : cap ?? "-"}
        </td>
        <td className="px-2 py-1 text-center">{r.open}</td>
        <td className={`px-2 py-1 text-center ${r.overdue ? "font-semibold text-red-700" : "text-gray-500"}`}>{r.overdue || "·"}</td>
        {r.weeks.map((n, i) => <td key={i} className="p-0">{cell(n, cap)}</td>)}
        <td className={`px-2 py-1 text-center ${r.atRisk ? "text-amber-800" : "text-gray-500"}`}>{r.atRisk || "·"}</td>
      </tr>
    );
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Workload</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">
            Open tasks by the week they fall due, against each person&apos;s weekly capacity. Red means more due that week than they can land. Each morning the Hub
            suggests moves for anyone over capacity across the next three weeks: hand a task to a teammate with room, or push back a date that isn&apos;t a compliance deadline.
            Nothing moves until someone accepts it in <Link href="/decisions" className="underline">Decisions</Link>.
          </p>
        </div>
        {me?.role === "admin" && (
          <div className="text-right">
            <button disabled={busy} onClick={propose} className="btn-ghost">{busy ? "Looking for moves…" : "Suggest moves"}</button>
            <div className="mt-1 text-[11px] text-gray-500">{msg ?? (moves.length ? <Link href="/decisions" className="underline">{moves.length} waiting in Decisions</Link> : "")}</div>
          </div>
        )}
      </div>
      {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : (
        <Section title="By week">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-xs">
              <thead className="text-gray-500">
                <tr>
                  <th className="py-1 pr-2 text-left font-medium">Person</th><th className="px-2 font-medium">Capacity / week</th><th className="px-2 font-medium">Open</th><th className="px-2 font-medium">Overdue</th>
                  {Array.from({ length: WEEKS }, (_, i) => <th key={i} className="px-2 font-medium">{i === 0 ? "This week" : `w/c ${format(addDays(w0, i * 7), "d MMM")}`}</th>)}
                  <th className="px-2 font-medium">At risk</th>
                </tr>
              </thead>
              <tbody>
                {team.map((p) => <Row key={p.id} id={p.id} name={p.full_name ?? p.email} cap={p.weekly_capacity} admin={me?.role === "admin"} />)}
                {others.map((p) => <Row key={p.id} id={p.id} name={`${p.full_name ?? p.email} (not on team)`} cap={null} admin={false} />)}
                <Row id="none" name="No person" cap={null} admin={false} />
              </tbody>
            </table>
          </div>
        </Section>
      )}
      {placeholders.length > 0 && (
        <Section title="Tasks without a person">
          <p className="mb-2 text-xs text-gray-500">Held under a label or an outside adviser. The Hub proposes a teammate for the labels (not for advisers).</p>
          <ul className="text-sm">{placeholders.map(([k, n]) => <li key={k}>{k}: {n}</li>)}</ul>
        </Section>
      )}
      {!isLoading && !team.length && <Empty>Set a weekly capacity for the delivery team to see who is over.</Empty>}
    </div>
  );
}
