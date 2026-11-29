"use client";

// Document findings the Hub folded away (repeats across versions / copies, or already covered by a task, issue or
// deadline), with a way to put any of them back in Decisions.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets } from "@/lib/hooks";
import { selectAll } from "@/lib/pages";

type R = { id: string; market_id: string | null; file_name: string; web_url: string | null;
  findings: { id: string; title: string; decision: string | null; fold?: { reason: string; target_title?: string } | null }[] };

export function FoldedFindings() {
  const invalidate = useInvalidate();
  const { data: markets = [] } = useMarkets();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const { data: rows = [] } = useQuery({
    queryKey: ["source_reviews", "folded"],
    queryFn: async () => (await selectAll((a, b) => sb().from("source_reviews").select("id,market_id,file_name,web_url,findings").order("id").range(a, b))) as R[],
  });
  const folded = useMemo(() => rows.flatMap((r) => (r.findings ?? []).filter((f) => f.decision?.startsWith("folded")).map((f) => ({ r, f }))), [rows]);
  const mk = (id: string | null) => (id ? markets.find((m) => m.id === id)?.code ?? "" : "Group");

  async function post(body: object, key: string) {
    setBusy(key); setMsg(null);
    const res = await fetch("/api/admin/docfold", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = await res.json().catch(() => ({}));
    setBusy(null);
    if (!res.ok) setMsg(j.error ?? `Error ${res.status}`);
    else if (key === "fold") setMsg(`Folded ${j.into_finding} repeats and ${j.into_hub} already in the Hub`);
    invalidate("source_reviews", "decisions");
  }

  return (
    <div className="card space-y-2 p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <button onClick={() => setOpen(!open)} className="text-left font-medium text-brand-700 underline">
          {folded.length} document finding{folded.length === 1 ? "" : "s"} folded away
        </button>
        <span className="text-xs text-gray-500">Repeats across versions and copies of the same document, or already covered by a task, issue or deadline. Folding is not a &ldquo;set aside&rdquo;: the Hub doesn&apos;t learn from it.</span>
        <button disabled={!!busy} onClick={() => post({ op: "fold" }, "fold")} className="btn-ghost ml-auto py-0.5 text-xs">{busy === "fold" ? "Reading findings…" : "Fold repeats now"}</button>
      </div>
      {msg && <p className="text-xs text-gray-600">{msg}</p>}
      {open && (
        <ul className="max-h-[480px] space-y-1 overflow-y-auto text-xs">
          {folded.map(({ r, f }) => (
            <li key={f.id} className="flex flex-wrap items-baseline gap-2 border-t border-gray-100 pt-1">
              <span className="min-w-0 flex-1">
                <b>{f.title}</b> <span className="text-gray-500">· {mk(r.market_id)} · {r.web_url ? <a href={r.web_url} target="_blank" rel="noreferrer" className="underline">{r.file_name}</a> : r.file_name}</span>
                <br /><span className="text-gray-600">{f.decision?.replace(/^folded: /, "")}{f.fold?.reason ? `. ${f.fold.reason}` : ""}</span>
              </span>
              <button disabled={!!busy} onClick={() => post({ op: "unfold", review_id: r.id, finding_id: f.id }, f.id)} className="text-brand-700 underline">{busy === f.id ? "…" : "Put back"}</button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
