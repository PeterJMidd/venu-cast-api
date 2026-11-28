"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe } from "@/lib/hooks";
import { renderMarkdown } from "@/lib/markdown";
import { Empty } from "@/components/ui";
import PrintButton from "@/components/PrintButton";

type Briefing = { id: string; week_start: string; body: string; generated_at: string };

export default function BriefingPage() {
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const [sel, setSel] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { data: list = [], isLoading } = useQuery({
    queryKey: ["briefings"],
    queryFn: async () => (await must(sb().from("briefings").select("*").order("week_start", { ascending: false }).limit(26))) as Briefing[],
  });
  const current = list.find((b) => b.id === sel) ?? list[0];

  async function generate() {
    setBusy(true);
    setErr(null);
    const r = await fetch("/api/admin/briefing", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    if (!r.ok) setErr(j.error ?? `Error ${r.status}`);
    invalidate("briefings");
  }

  if (me && me.role !== "admin" && !me.all_markets) return <Empty>The weekly briefing covers every market, so it is only shown to people with access to all markets.</Empty>;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Weekly briefing</h1>
          <p className="text-sm text-gray-500">A one-page update on the international business, written every Monday morning from what changed in the Hub.</p>
        </div>
        <div className="flex gap-2">{current && <PrintButton />}
        {me?.role === "admin" && <button onClick={generate} disabled={busy} className="btn-ghost">{busy ? "Writing… (about a minute)" : "Refresh this week's"}</button>}</div>
      </div>
      {err && <p className="text-sm text-red-600">{err}</p>}
      {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : !current ? <Empty>No briefing yet. The first one is written on Monday morning.</Empty> : (
        <div className="grid gap-4 lg:grid-cols-[200px_1fr] print:block">
          <div className="card p-2 no-print">
            <ul>{list.map((b) => (
              <li key={b.id}><button onClick={() => setSel(b.id)} className={`w-full rounded px-2 py-1.5 text-left text-sm ${current.id === b.id ? "bg-brand-50 font-semibold text-brand-700" : "hover:bg-gray-50"}`}>
                Week of {format(parseISO(b.week_start), "d MMM yyyy")}</button></li>
            ))}</ul>
          </div>
          <article className="card p-6">
            <div className="mb-3 text-xs text-gray-400">Week of {format(parseISO(current.week_start), "d MMMM yyyy")} · written {new Date(current.generated_at).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}</div>
            <div className="prose-hub" dangerouslySetInnerHTML={{ __html: renderMarkdown(current.body) }} />
          </article>
        </div>
      )}
    </div>
  );
}
