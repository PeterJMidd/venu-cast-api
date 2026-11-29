"use client";

// Trends: is the team getting on top of the work? Daily snapshots of the Hub's key numbers (from 29 Nov 2026,
// when the Hub went live) and relevant international email per week (from the six-month email history import).
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useMarkets, useMe } from "@/lib/hooks";
import { METRICS, type MetricKey, type Metrics } from "@/lib/metrics";
import { TrendChart } from "@/components/TrendChart";
import { Empty, Section } from "@/components/ui";

const SHOWN: MetricKey[] = ["open", "overdue", "at_risk", "done_7d", "added_7d", "unassigned", "waits_open", "proposals_waiting", "drafts_waiting", "overdue_filings", "money_overdue", "decisions_waiting"];

export default function TrendsPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const seeAll = me?.role === "admin" || !!(me as { all_markets?: boolean } | undefined)?.all_markets;
  const [pick, setPick] = useState<string>("");
  const market = pick || (seeAll ? "ALL" : markets[0]?.id ?? "");
  const { data: rows = [], isLoading } = useQuery({
    queryKey: ["daily_metrics", market],
    enabled: !!market,
    queryFn: async () => (await must(sb().from("daily_metrics").select("day,metrics").eq("market_key", market).order("day").limit(400))) as { day: string; metrics: Metrics }[],
  });
  const { data: email } = useQuery({
    queryKey: ["trends_email", market],
    enabled: !!market,
    queryFn: async () => { const r = await fetch(`/api/trends/email?market=${market}`); return r.ok ? ((await r.json()).weeks as { week: string; n: number }[]) : []; },
  });
  const series = useMemo(() => Object.fromEntries(SHOWN.map((k) => [k, rows.map((r) => ({ x: r.day, y: r.metrics[k] ?? null }))])), [rows]);
  const visible = SHOWN.filter((k) => series[k]?.some((p) => p.y != null));
  const days = rows.length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Trends</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">
            Is the team getting on top of the work? The Hub records its key numbers every hour (the latest of the day is kept).
            {days < 8 ? ` History started when the Hub went live, so there ${days === 1 ? "is 1 day" : `are ${days} days`} so far; the lines fill in from here.` : ""}
            {" "}Email activity goes back to the start of the email history import.
          </p>
        </div>
        <select value={market} onChange={(e) => setPick(e.target.value)} className="input w-auto">
          {seeAll && <option value="ALL">Whole business</option>}
          {markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
      </div>
      <Section title="Relevant international email per week">
        {!email ? <p className="text-sm text-gray-500">Loading…</p> : email.length === 0 ? <Empty>No email for this market yet.</Empty> :
          <TrendChart wide title="Emails (latest week so far)" kind="bar" points={email.map((w) => ({ x: w.week, y: w.n }))} note="Counted by the week each email arrived. Busy weeks usually mean a deal, a filing or a problem in play." />}
      </Section>
      <Section title="The work, day by day">
        {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : !visible.length ? <Empty>No snapshots yet. The first is taken within the hour.</Empty> : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {visible.map((k) => <TrendChart key={k} title={METRICS[k]} points={series[k]} />)}
          </div>
        )}
      </Section>
    </div>
  );
}
