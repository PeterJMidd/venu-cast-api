"use client";

// My work: everything the signed-in person owns, in one place.
import Link from "next/link";
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useActions, useMarkets, useMe } from "@/lib/hooks";
import { dueState, fmtDate, streamLabel } from "@/lib/format";
import ActionList from "@/components/ActionList";
import { Empty, Kpi, Pill, Section } from "@/components/ui";
import { CalendarSubscribe } from "@/components/CalendarSubscribe";

export default function MyWork() {
  const { data: me } = useMe();
  const { data: actions = [] } = useActions({ openOnly: true });
  const { data: markets = [] } = useMarkets();
  const mine = useMemo(() => actions.filter((a) => a.assignee_id === me?.id), [actions, me]);
  const overdue = mine.filter((a) => dueState(a) === "overdue");
  const soon = mine.filter((a) => dueState(a) === "soon");
  const later = mine.filter((a) => ["later", "none"].includes(dueState(a)));

  const { data: checklist = [] } = useQuery({
    queryKey: ["my_checklist", me?.id],
    enabled: !!me,
    queryFn: async () => (await must(sb().from("checklist_items").select("id,market_id,stream,title,status,due_date")
      .eq("owner_id", me!.id).not("status", "in", "(done,na)").order("due_date", { nullsFirst: false }))) as
      { id: string; market_id: string; stream: string; title: string; status: string; due_date: string | null }[],
  });
  const { data: issues = [] } = useQuery({
    queryKey: ["my_issues", me?.id],
    enabled: !!me,
    queryFn: async () => (await must(sb().from("issues").select("id,market_id,title,severity,status,raised_at")
      .eq("owner_id", me!.id).neq("status", "resolved"))) as { id: string; market_id: string | null; title: string; severity: string; status: string; raised_at: string }[],
  });
  const myIds = mine.map((a) => a.id);
  const { data: updates = [] } = useQuery({
    queryKey: ["my_updates", myIds.join(",")],
    enabled: myIds.length > 0,
    queryFn: async () => (await must(sb().from("comments").select("id,action_id,body,author_text,author_id,created_at")
      .in("action_id", myIds.slice(0, 300)).gte("created_at", new Date(Date.now() - 7 * 86400_000).toISOString())
      .order("created_at", { ascending: false }).limit(20))) as { id: string; action_id: string; body: string; author_text: string | null; author_id: string | null; created_at: string }[],
  });
  const others = updates.filter((u) => u.author_id !== me?.id);
  const mk = (id: string | null) => markets.find((m) => m.id === id);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold">My work{me?.full_name ? ` — ${me.full_name.split(" ")[0]}` : ""}</h1>
        <p className="text-sm text-gray-500">Everything assigned to you across the international markets.</p>
      </div>
      <details className="text-sm"><summary className="cursor-pointer text-brand-700 underline">See your tasks in Outlook</summary><div className="mt-2"><CalendarSubscribe /></div></details>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Kpi label="Overdue" value={overdue.length} tone={overdue.length ? "red" : "green"} />
        <Kpi label="Due in 14 days" value={soon.length} tone={soon.length ? "amber" : "default"} />
        <Kpi label="Checklist items" value={checklist.length} />
        <Kpi label="Issues I own" value={issues.length} tone={issues.length ? "amber" : "default"} />
      </div>
      <div className="grid gap-5 lg:grid-cols-2">
        <Section title={`Overdue (${overdue.length})`}><ActionList actions={overdue} empty="Nothing overdue." /></Section>
        <Section title={`Due in the next 14 days (${soon.length})`}><ActionList actions={soon} empty="Nothing due in the next two weeks." /></Section>
        <Section title={`Later or no date (${later.length})`}><ActionList actions={later.slice(0, 30)} empty="Nothing else." /></Section>
        <Section title="New updates on my actions (7 days)">
          {others.length === 0 ? <Empty>No new updates from others.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {others.map((u) => {
                const a = mine.find((x) => x.id === u.action_id);
                return (
                  <li key={u.id} className="py-2 text-sm">
                    <Link href={`/me?action=${u.action_id}`} scroll={false} className="font-medium hover:underline">{a?.title}</Link>
                    <div className="text-[11px] text-gray-500">{u.author_text ?? "Team member"} · {fmtDate(u.created_at.slice(0, 10))}</div>
                    <div className="line-clamp-2 text-xs text-gray-700">{u.body.replace(/[*_#]/g, "")}</div>
                  </li>
                );
              })}
            </ul>
          )}
        </Section>
        <Section title={`Checklist items I own (${checklist.length})`}>
          {checklist.length === 0 ? <Empty>None.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {checklist.map((c) => (
                <li key={c.id} className="flex items-center gap-2 py-1.5 text-sm">
                  <Link href={`/markets/${mk(c.market_id)?.code}`} className="flex-1 truncate hover:underline">{c.title}</Link>
                  <span className="text-[11px] text-gray-500">{mk(c.market_id)?.code} · {streamLabel(c.stream)}</span>
                  <Pill status={c.status} />
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title={`Issues I own (${issues.length})`}>
          {issues.length === 0 ? <Empty>None.</Empty> : (
            <ul className="divide-y divide-gray-100">
              {issues.map((i) => (
                <li key={i.id} className="flex items-center gap-2 py-1.5 text-sm">
                  <span className={`w-14 text-[11px] font-semibold uppercase ${["high", "critical"].includes(i.severity) ? "text-red-600" : "text-amber-700"}`}>{i.severity}</span>
                  <Link href="/issues" className="flex-1 truncate hover:underline">{i.title}</Link>
                  <span className="text-[11px] text-gray-500">{mk(i.market_id)?.code ?? "Group"}</span>
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>
    </div>
  );
}
