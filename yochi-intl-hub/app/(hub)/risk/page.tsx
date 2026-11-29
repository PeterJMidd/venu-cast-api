"use client";

// At risk: every open task due in the next three weeks (or overdue) that the morning check rated at risk or late,
// with why and the next step that would unblock it. Owners are told when one of their tasks turns at risk.
import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { differenceInCalendarDays, format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";
import { selectAll } from "@/lib/pages";

type R = { id: string; title: string; due_date: string; market_id: string | null; assignee_id: string | null; assignee_text: string | null; priority: string;
  risk: "on_track" | "at_risk" | "late" | null; risk_note: string | null; risk_next_step: string | null; risk_checked_at: string | null; risk_since: string | null };

export default function RiskPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const { data: people = [] } = useProfiles();
  const invalidate = useInvalidate();
  const { data: rows = [], isLoading } = useQuery({
    queryKey: ["actions", "risk"],
    queryFn: async () => (await selectAll((a, b) => sb().from("actions")
      .select("id,title,due_date,market_id,assignee_id,assignee_text,priority,risk,risk_note,risk_next_step,risk_checked_at,risk_since")
      .not("status", "in", "(done,cancelled)").not("risk", "is", null).order("due_date").order("id").range(a, b))) as R[],
  });
  const [mine, setMine] = useState(false);
  const [owner, setOwner] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const shown = useMemo(() => rows.filter((r) => (!mine || r.assignee_id === me?.id) && (!owner || (r.assignee_id ?? "none") === owner)), [rows, mine, owner, me]);
  const mk = (id: string | null) => (id ? markets.find((m) => m.id === id)?.code ?? "" : "Group");
  const who = (r: R) => people.find((p) => p.id === r.assignee_id)?.full_name ?? r.assignee_text ?? "Unassigned";
  const late = shown.filter((r) => r.risk === "late");
  const atRisk = shown.filter((r) => r.risk === "at_risk");
  const ok = shown.filter((r) => r.risk === "on_track");
  const checked = rows.map((r) => r.risk_checked_at).filter(Boolean).sort().pop();

  async function recheck(ids?: string[]) {
    setBusy(ids?.[0] ?? "all"); setMsg(null);
    const r = await fetch("/api/admin/risk", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(ids ? { ids } : {}) });
    const j = await r.json().catch(() => ({}));
    setBusy(null);
    setMsg(r.ok ? `Checked ${j.checked}: ${j.late} late, ${j.at_risk} at risk, ${j.on_track} on track` : j.error ?? `Error ${r.status}`);
    invalidate("actions");
  }

  const Row = ({ r }: { r: R }) => {
    const d = differenceInCalendarDays(parseISO(r.due_date), parseISO(today));
    return (
      <li className="space-y-1 p-3 text-sm">
        <div className="flex flex-wrap items-start gap-2">
          <div className="min-w-0 flex-1">
            <Link href={`/risk?action=${r.id}`} className="font-medium text-brand-700 underline">{r.title}</Link>
            <p className="text-xs text-gray-500">
              {mk(r.market_id)} · {who(r)} · due {format(parseISO(r.due_date), "d MMM")} ({d < 0 ? `${-d} day${d === -1 ? "" : "s"} overdue` : d === 0 ? "today" : `in ${d} day${d === 1 ? "" : "s"}`})
              {r.risk !== "on_track" && r.risk_since ? ` · flagged ${format(parseISO(r.risk_since), "d MMM")}` : ""}
            </p>
          </div>
          {me?.role === "admin" && <button disabled={!!busy} onClick={() => recheck([r.id])} className="text-xs text-brand-700 underline">{busy === r.id ? "Checking…" : "Re-check"}</button>}
        </div>
        {r.risk_note && <p className="text-xs text-gray-700">{r.risk_note}</p>}
        {r.risk_next_step && r.risk !== "on_track" && <p className="text-xs"><b>Next step:</b> {r.risk_next_step}</p>}
      </li>
    );
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">At risk</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">
            Every morning the Hub reads the latest updates, emails and waits on each open task due in the next three weeks and rates whether it will land on time.
            Owners get a task notification when one of theirs turns at risk.{checked ? ` Last checked ${format(parseISO(checked), "d MMM, h:mm a")}.` : ""}
          </p>
        </div>
        {me?.role === "admin" && <button disabled={!!busy} onClick={() => recheck()} className="btn-ghost">{busy === "all" ? "Checking…" : "Check now"}</button>}
      </div>
      <div className="card flex flex-wrap items-center gap-3 p-3 text-sm">
        <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={mine} onChange={(e) => setMine(e.target.checked)} /> Only my tasks</label>
        <select value={owner} onChange={(e) => setOwner(e.target.value)} className="input w-auto">
          <option value="">Everyone</option>
          {people.filter((p) => rows.some((r) => r.assignee_id === p.id)).map((p) => <option key={p.id} value={p.id}>{p.full_name ?? p.email}</option>)}
          {rows.some((r) => !r.assignee_id) && <option value="none">Unassigned</option>}
        </select>
        {msg && <span className="text-xs text-gray-600">{msg}</span>}
      </div>
      {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : shown.length === 0 ? <Empty>Nothing rated yet. The check runs every morning.</Empty> : <>
        <Section title={`Late (${late.length})`}>{late.length ? <ul className="divide-y divide-gray-100">{late.map((r) => <Row key={r.id} r={r} />)}</ul> : <Empty>Nothing late.</Empty>}</Section>
        <Section title={`At risk (${atRisk.length})`}>{atRisk.length ? <ul className="divide-y divide-gray-100">{atRisk.map((r) => <Row key={r.id} r={r} />)}</ul> : <Empty>Nothing at risk.</Empty>}</Section>
        <Section title={`On track (${ok.length})`}>{ok.length ? <ul className="divide-y divide-gray-100">{ok.map((r) => <Row key={r.id} r={r} />)}</ul> : <Empty>None.</Empty>}</Section>
      </>}
    </div>
  );
}
