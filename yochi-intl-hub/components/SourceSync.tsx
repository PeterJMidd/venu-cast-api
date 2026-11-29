"use client";

// SharePoint "1.International Confidential" kept in step with the Hub: the last check,
// what is waiting to be read, and the latest documents read with what they changed.
import Link from "next/link";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { localDay, fmtDate } from "@/lib/format";
import { selectAll } from "@/lib/pages";

type Run = { started_at: string; finished_at: string | null; files: number | null; new_files: number | null; changed: number | null; removed: number | null; error: string | null };
type Rv = { id: string; market_id: string | null; file_name: string; web_url: string | null; summary: string | null; findings: { decision: string | null }[]; created_at: string };

export default function SourceSync() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [msg, setMsg] = useState<string | null>(null);
  const { data } = useQuery({
    queryKey: ["source_sync"],
    queryFn: async () => {
      const s = sb();
      const [runs, counts, reviews] = await Promise.all([
        must(s.from("source_runs").select("*").order("started_at", { ascending: false }).limit(1)),
        selectAll((a, b) => s.from("source_files").select("review_status").is("deleted_at", null).order("item_id").range(a, b)),   // 1,800+ files
        must(s.from("source_reviews").select("id,market_id,file_name,web_url,summary,findings,created_at").order("created_at", { ascending: false }).limit(12)),
      ]);
      const by: Record<string, number> = {};
      for (const c of counts as { review_status: string }[]) by[c.review_status] = (by[c.review_status] ?? 0) + 1;
      return { run: (runs as Run[])[0], by, reviews: reviews as Rv[] };
    },
    refetchInterval: 60_000,
  });
  if (!data) return null;
  const waiting = (data.by.new ?? 0) + (data.by.changed ?? 0) + (data.by.queued ?? 0) + (data.by.reviewing ?? 0);
  const total = Object.values(data.by).reduce((a, b) => a + b, 0);
  const name = (id: string | null) => markets.find((m) => m.id === id)?.name ?? "Group";

  return (
    <div className="space-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-3 text-xs text-gray-600">
        <span>{total.toLocaleString()} files tracked in <b>1.International Confidential</b></span>
        {data.run && <span>· last checked {fmtDate(localDay(data.run.started_at))}{data.run.error ? <span className="text-red-600"> (failed: {data.run.error.slice(0, 80)})</span> : data.run.new_files != null ? ` (${data.run.new_files} new, ${data.run.changed} changed, ${data.run.removed} removed)` : " (running…)"}</span>}
        <span>· {data.by.reviewed ?? 0} read{waiting ? <>, <b className="text-brand-700">{waiting} waiting to be read</b> (a few every 5 minutes)</> : ""}{data.by.failed ? <span className="text-amber-700">, {data.by.failed} could not be read</span> : ""}</span>
        {me?.role === "admin" && <button onClick={async () => { await fetch("/api/admin/source/sync", { method: "POST" }); setMsg("Checking SharePoint for new and changed files - give it a few minutes."); invalidate("source_sync"); }}
          className="btn-ghost ml-auto py-0.5 text-[11px]">Check SharePoint now</button>}
      </div>
      {msg && <p className="text-xs text-gray-500">{msg}</p>}
      {data.reviews.length > 0 && (
        <ul className="divide-y divide-gray-100 rounded-lg border border-gray-200">
          {data.reviews.map((r) => {
            const open = r.findings.filter((f) => !f.decision).length;
            return (
              <li key={r.id} className="px-3 py-2">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-gray-500">{fmtDate(localDay(r.created_at))} · {name(r.market_id)}</span>
                  {r.web_url ? <a href={r.web_url} target="_blank" rel="noreferrer" className="font-medium text-brand-700 underline">{r.file_name}</a> : <span className="font-medium">{r.file_name}</span>}
                  {open > 0 ? <Link href="/decisions" className="ml-auto rounded bg-amber-50 px-1.5 text-[11px] font-semibold text-amber-800">{open} update{open === 1 ? "" : "s"} to decide</Link>
                    : <span className="ml-auto text-[11px] text-emerald-700">{r.findings.length ? "decided" : "nothing to change"}</span>}
                </div>
                {r.summary && <div className="mt-0.5 line-clamp-2 text-xs text-gray-600">{r.summary}</div>}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
