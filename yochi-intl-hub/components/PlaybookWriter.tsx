"use client";

// Ask the research agent to write (or extend) a playbook on a topic.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate } from "@/lib/hooks";

type Job = { id: string; topic: string; status: string; error: string | null; knowledge_id: string | null; created_at: string };

export default function PlaybookWriter({ onOpen }: { onOpen: (id: string) => void }) {
  const invalidate = useInvalidate();
  const [topic, setTopic] = useState("");
  const [country, setCountry] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const { data: jobs = [] } = useQuery({
    queryKey: ["knowledge_jobs"],
    queryFn: async () => (await must(sb().from("knowledge_jobs").select("*").order("created_at", { ascending: false }).limit(20))) as Job[],
    refetchInterval: (q) => ((q.state.data as Job[] | undefined)?.some((j) => j.status === "queued" || j.status === "running") ? 10000 : false),
  });
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running");
  const [seen, setSeen] = useState(0);
  if (jobs.filter((j) => j.status === "done").length !== seen) { setSeen(jobs.filter((j) => j.status === "done").length); invalidate("knowledge"); }

  async function go(body: Record<string, unknown>) {
    setErr(null);
    const r = await fetch("/api/knowledge/write", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    else setTopic("");
    invalidate("knowledge_jobs");
  }

  return (
    <div className="card p-3">
      <div className="mb-1 text-xs font-semibold uppercase text-gray-500">Write a playbook with the research agent</div>
      <form onSubmit={(e) => { e.preventDefault(); if (topic.trim()) go({ topic, country }); }} className="flex flex-wrap gap-2">
        <input value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="e.g. How to register for sales tax in Texas" className="input min-w-[16rem] flex-1 text-sm" />
        <input value={country} onChange={(e) => setCountry(e.target.value)} placeholder="Country" className="input w-32 text-sm" />
        <button className="btn-primary text-sm">Write it</button>
        <button type="button" onClick={() => go({ suggested: true })} className="btn-ghost text-sm">Write the suggested set</button>
      </form>
      <p className="mt-1 text-[11px] text-gray-500">The agent researches official sources, our SharePoint documents and the Hub (actions, advisers, filings) and writes a step-by-step page with deadlines, state-by-state differences, our specifics and links. Each takes 3–6 minutes.</p>
      {err && <p className="mt-1 text-xs text-red-600">{err}</p>}
      {jobs.length > 0 && (
        <ul className="mt-2 space-y-0.5 text-xs">{jobs.slice(0, 10).map((j) => (
          <li key={j.id} className="flex items-center gap-2">
            <span className={j.status === "done" ? "text-emerald-700" : j.status === "failed" ? "text-red-600" : "animate-pulse text-brand-700"}>
              {j.status === "done" ? "✓" : j.status === "failed" ? "✕" : j.status === "running" ? "writing…" : "queued"}</span>
            <span className="truncate">{j.topic}</span>
            {j.knowledge_id && <button onClick={() => onOpen(j.knowledge_id!)} className="shrink-0 text-brand-700 underline">Open</button>}
            {j.error && <span className="truncate text-red-600">{j.error}</span>}
          </li>
        ))}</ul>
      )}
      {active.length > 0 && <p className="mt-1 text-[11px] text-gray-500">{active.length} in progress; you can leave this page.</p>}
    </div>
  );
}
