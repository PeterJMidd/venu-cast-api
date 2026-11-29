"use client";

// Waiting on others: every open task blocked on someone else's reply or action, how long it has waited,
// and a ready chase draft for advisers and partners who have gone quiet (drafts only - you send them).
import Link from "next/link";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { differenceInCalendarDays, format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { DraftCard, type Draft } from "@/components/AgentPanel";
import { Empty, Section } from "@/components/ui";

type W = { id: string; action_id: string; party_type: string; party_name: string; party_email: string | null; waiting_for: string; since: string; last_heard: string | null;
  chase_after: string; chases: number; status: string; last_draft_id: string | null;
  actions: { title: string; due_date: string | null; market_id: string | null } | null; email_drafts: Draft | null };

export default function WaitingPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const { data: rows = [], isLoading } = useQuery({
    queryKey: ["waits"],
    queryFn: async () => (await must(sb().from("waits").select("*, actions(title,due_date,market_id), email_drafts:last_draft_id(*)").neq("status", "resolved").order("since"))) as W[],
  });
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const days = (d: string) => differenceInCalendarDays(parseISO(today), parseISO(d));
  const mk = (id: string | null | undefined) => (id ? markets.find((m) => m.id === id)?.code ?? "" : "Group");

  async function chase(id: string) {
    setBusy(id); setErr(null);
    const r = await fetch("/api/admin/waits/chase", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ id }) });
    const j = await r.json().catch(() => ({}));
    setBusy(null);
    if (!r.ok) setErr(j.error ?? `Error ${r.status}`);
    invalidate("waits", "email_drafts");
  }
  async function resolve(id: string) {
    await must(sb().from("waits").update({ status: "resolved", resolved_at: new Date().toISOString() }).eq("id", id).select("id"));
    invalidate("waits");
  }

  const escalate = rows.filter((r) => r.status === "escalate");
  const external = rows.filter((r) => r.status !== "escalate" && r.party_type === "external");
  const internal = rows.filter((r) => r.party_type === "internal");
  const Row = ({ w }: { w: W }) => (
    <li className="space-y-1 p-3 text-sm">
      <div className="flex flex-wrap items-start gap-2">
        <div className="min-w-0 flex-1">
          <p><span className="font-medium">{w.party_name}</span>{w.party_email && <span className="text-gray-500"> &lt;{w.party_email}&gt;</span>}: {w.waiting_for}</p>
          <p className="text-xs text-gray-500">
            <Link href={`/waiting?action=${w.action_id}`} className="text-brand-700 underline">{w.actions?.title}</Link> · {mk(w.actions?.market_id)}
            {w.actions?.due_date ? ` · due ${format(parseISO(w.actions.due_date), "d MMM")}` : ""} · waiting {days(w.since)} day{days(w.since) === 1 ? "" : "s"} (since {format(parseISO(w.since), "d MMM")})
            {w.last_heard ? ` · last heard ${format(parseISO(w.last_heard), "d MMM")}` : ""}
            {w.party_type === "external" ? ` · ${w.chases ? `chased ${w.chases}×, ` : ""}next chase ${format(parseISO(w.chase_after), "d MMM")}` : ""}
          </p>
        </div>
        {canEdit && <div className="flex gap-2 text-xs">
          {w.party_type === "external" && <button disabled={busy === w.id} onClick={() => chase(w.id)} className="text-brand-700 underline">{busy === w.id ? "Drafting…" : "Draft a chase now"}</button>}
          <button onClick={() => resolve(w.id)} className="text-gray-500 underline">No longer waiting</button>
        </div>}
      </div>
      {w.email_drafts && w.email_drafts.status === "draft" && <ul><DraftCard d={w.email_drafts} canEdit={canEdit} /></ul>}
    </li>
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">Waiting on others</h1>
        <p className="mt-1 max-w-3xl text-sm text-gray-600">
          Tasks whose next step depends on someone else. The Hub works this out from each task&apos;s emails and updates, prepares a chase draft each morning for advisers
          and partners who have gone quiet (you send it from Outlook; nothing is sent automatically), and flags anyone still silent after three chases.
        </p>
      </div>
      {err && <p className="rounded bg-red-50 px-3 py-2 text-sm text-red-700">{err}</p>}
      {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : rows.length === 0 ? <Empty>Nothing is waiting on anyone. Waits appear as the Hub reads new evidence on each task.</Empty> : <>
        {escalate.length > 0 && <Section title={`Escalate: no reply after ${3} chases (${escalate.length})`}>
          <p className="mb-2 text-xs text-gray-500">Call them, or go through the partner lead or the engagement partner.</p>
          <ul className="divide-y rounded border border-red-200">{escalate.map((w) => <Row key={w.id} w={w} />)}</ul></Section>}
        <Section title={`Advisers, partners and others (${external.length})`}>
          {external.length ? <ul className="divide-y rounded border">{external.map((w) => <Row key={w.id} w={w} />)}</ul> : <Empty>None.</Empty>}
        </Section>
        <Section title={`People at Yo-Chi (${internal.length})`}>
          {internal.length ? <ul className="divide-y rounded border">{internal.map((w) => <Row key={w.id} w={w} />)}</ul> : <Empty>None.</Empty>}
        </Section>
      </>}
    </div>
  );
}
