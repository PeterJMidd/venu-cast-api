"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import { renderMarkdown } from "@/lib/markdown";
import { Empty, Section } from "@/components/ui";

type Q = { id: string; question: string; answer: string | null; status: string; created_at: string; sources: { kind: string; title: string; url?: string }[] };

export default function AskPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [q, setQ] = useState("");
  const [market, setMarket] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { data: history = [] } = useQuery({
    queryKey: ["questions"],
    enabled: !!me,
    refetchInterval: (query) => ((query.state.data as Q[] | undefined)?.some((x) => x.status === "pending") ? 5000 : false),
    queryFn: async () => (await must(sb().from("questions").select("*").eq("asked_by", me!.id).order("created_at", { ascending: false }).limit(30))) as Q[],
  });

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question: q.trim(), market_id: market || null }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
      setQ("");
      await invalidate("questions");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Ask the Hub</h1>
        <p className="text-sm text-gray-500">
          Ask anything — &ldquo;Where are we on Hong Kong?&rdquo;, &ldquo;What is outstanding for the UK audit?&rdquo;, &ldquo;How do we open a bank account in Texas?&rdquo;.
          The answer draws on actions, issues, documents, contacts, the Yo-Chi data lake, SharePoint and web research, with sources.
        </p>
      </div>
      <form onSubmit={ask} className="card space-y-2 p-4">
        <textarea rows={3} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Type a question…" className="input" />
        <div className="flex flex-wrap items-center gap-2">
          <select value={market} onChange={(e) => setMarket(e.target.value)} className="input w-auto">
            <option value="">Any market</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <button disabled={busy || !q.trim()} className="btn-primary">{busy ? "Asking…" : "Ask"}</button>
          {err && <span className="text-sm text-red-600">{err}</span>}
        </div>
      </form>
      <Section title="Your questions">
        {history.length === 0 ? <Empty>No questions yet.</Empty> : (
          <div className="space-y-4">
            {history.map((h) => (
              <div key={h.id} className="rounded-lg border border-gray-100 p-3">
                <div className="text-sm font-semibold">{h.question}</div>
                <div className="mb-2 text-[11px] text-gray-400">{fmtDate(h.created_at.slice(0, 10))}</div>
                {h.status === "pending" && <p className="text-sm text-gray-500">Researching…</p>}
                {h.status === "failed" && <p className="text-sm text-red-600">Could not answer this one. Try rephrasing.</p>}
                {h.answer && <div className="prose-hub" dangerouslySetInnerHTML={{ __html: renderMarkdown(h.answer) }} />}
                {h.sources?.length > 0 && (
                  <ul className="mt-2 flex flex-wrap gap-1">
                    {h.sources.map((s, i) => (
                      <li key={i} className="rounded bg-gray-100 px-1.5 py-0.5 text-[10px] text-gray-600">
                        {s.url && /^https?:\/\//.test(s.url) ? <a href={s.url} target="_blank" rel="noreferrer" className="underline">{s.title}</a> : s.title}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ))}
          </div>
        )}
      </Section>
    </div>
  );
}
