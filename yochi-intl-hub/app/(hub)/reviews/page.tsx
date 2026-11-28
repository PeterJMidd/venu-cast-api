"use client";

import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO, subMonths } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { renderMarkdown } from "@/lib/markdown";
import { Empty, Rag } from "@/components/ui";
import PrintButton from "@/components/PrintButton";

type Review = { id: string; market_id: string | null; period: string; rag: string | null; body: string; generated_at: string };

export default function ReviewsPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [period, setPeriod] = useState(format(subMonths(new Date(), 1), "yyyy-MM"));
  const [sel, setSel] = useState<string>("GROUP");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const canBuild = me?.role === "admin" || me?.role === "member";
  const seesAll = me?.role === "admin" || me?.all_markets;

  const { data: reviews = [], isLoading } = useQuery({
    queryKey: ["market_reviews", period],
    queryFn: async () => (await must(sb().from("market_reviews").select("*").eq("period", `${period}-01`))) as Review[],
  });
  const reviewable = useMemo(() => markets.filter((m) => m.confirmed && ["signed", "setting_up", "trading"].includes(m.stage)), [markets]);
  const current = sel === "GROUP" ? reviews.find((r) => r.market_id === null) : reviews.find((r) => r.market_id === markets.find((m) => m.code === sel)?.id);
  const title = sel === "GROUP" ? "International business (group)" : markets.find((m) => m.code === sel)?.name;

  async function build(code: string) {
    setBusy(code);
    setErr(null);
    const r = await fetch("/api/reviews", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ market: code, period }) });
    const j = await r.json().catch(() => ({}));
    setBusy(null);
    if (!r.ok) setErr(j.error ?? `Error ${r.status}`);
    invalidate("market_reviews");
  }

  const months = Array.from({ length: 12 }, (_, i) => format(subMonths(new Date(), i), "yyyy-MM"));
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Monthly reviews</h1>
          <p className="text-sm text-gray-500">One review per market each month (progress, money, risks, decisions, next month), plus a group review. Written automatically on the 12th; rebuild any time.</p>
        </div>
        <div className="flex items-center gap-2">
          <select value={period} onChange={(e) => setPeriod(e.target.value)} className="input w-auto">
            {months.map((m) => <option key={m} value={m}>{format(parseISO(`${m}-01`), "MMMM yyyy")}</option>)}
          </select>
          {current && <PrintButton />}
        </div>
      </div>
      {err && <p className="text-sm text-red-600">{err}</p>}
      <div className="grid gap-4 lg:grid-cols-[240px_1fr] print:block">
        <div className="card p-2 no-print">
          <ul className="space-y-0.5">
            {seesAll && (
              <li><button onClick={() => setSel("GROUP")} className={`flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm ${sel === "GROUP" ? "bg-brand-50 font-semibold text-brand-700" : "hover:bg-gray-50"}`}>
                {(() => { const r = reviews.find((x) => x.market_id === null); return r?.rag ? <Rag rag={r.rag} /> : <span className="inline-block h-2.5 w-2.5 rounded-full border border-gray-300" />; })()}
                Group review</button></li>
            )}
            {reviewable.map((m) => {
              const r = reviews.find((x) => x.market_id === m.id);
              return (
                <li key={m.id}><button onClick={() => setSel(m.code)} className={`flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm ${sel === m.code ? "bg-brand-50 font-semibold text-brand-700" : "hover:bg-gray-50"}`}>
                  {r?.rag ? <Rag rag={r.rag} /> : <span className="inline-block h-2.5 w-2.5 rounded-full border border-gray-300" />}
                  <span className="truncate">{m.name}</span></button></li>
              );
            })}
          </ul>
        </div>
        <article className="card p-6">
          <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-xl font-bold">{current?.rag && <Rag rag={current.rag} className="h-3 w-3" />}{title}</h2>
              <div className="text-xs text-gray-400">{format(parseISO(`${period}-01`), "MMMM yyyy")} review{current ? ` · written ${new Date(current.generated_at).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}` : ""}</div>
            </div>
            {canBuild && (sel !== "GROUP" || me?.role === "admin") && (
              <button onClick={() => build(sel)} disabled={!!busy} className="btn-ghost">{busy === sel ? "Writing… (about a minute)" : current ? "Rebuild" : "Write review"}</button>
            )}
          </div>
          {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : current
            ? <div className="prose-hub" dangerouslySetInnerHTML={{ __html: renderMarkdown(current.body) }} />
            : <Empty>No review for this month yet.{sel === "GROUP" ? " Write the market reviews first; the group review draws on them." : ""}</Empty>}
        </article>
      </div>
    </div>
  );
}
