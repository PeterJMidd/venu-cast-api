"use client";

// Keeps a knowledge page current: when it was last checked against official
// sources, when the next automatic re-check is due, "Re-check now", what the last
// re-check changed, and every earlier version of the page (nothing is lost).
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useProfiles } from "@/lib/hooks";
import { fmtDate, localDay } from "@/lib/format";
import { renderMarkdown } from "@/lib/markdown";
import type { Knowledge } from "@/lib/types";

type Version = { id: string; title: string; body: string; saved_by: string | null; saved_at: string };
type Job = { id: string; status: string; error: string | null; finished_at: string | null };
const CYCLES: [number | null, string][] = [[30, "monthly"], [90, "every 3 months"], [180, "every 6 months"], [365, "yearly"], [null, "never"]];
const day = (d: string) => fmtDate(d.length > 10 ? localDay(d) : d);

export function nextCheck(k: Knowledge) {
  if (!k.review_every_days) return null;
  return new Date(Date.parse(k.reviewed_at ?? k.updated_at) + k.review_every_days * 86400_000);
}

export default function KnowledgeReview({ k, canEdit }: { k: Knowledge; canEdit: boolean }) {
  const invalidate = useInvalidate();
  const { data: people = [] } = useProfiles();
  const [view, setView] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { data: versions = [] } = useQuery({
    queryKey: ["knowledge_versions", k.id],
    queryFn: async () => (await must(sb().from("knowledge_versions").select("id,title,body,saved_by,saved_at").eq("knowledge_id", k.id).order("saved_at", { ascending: false }).limit(50))) as Version[],
  });
  const { data: job } = useQuery({
    queryKey: ["knowledge_jobs", "refresh", k.id],
    queryFn: async () => ((await must(sb().from("knowledge_jobs").select("id,status,error,finished_at").eq("knowledge_id", k.id).eq("kind", "refresh").order("created_at", { ascending: false }).limit(1))) as Job[])[0] ?? null,
    refetchInterval: (q) => { const j = q.state.data as Job | null | undefined; return j && (j.status === "queued" || j.status === "running") ? 10000 : false; },
  });
  const checking = job?.status === "queued" || job?.status === "running";
  const [wasChecking, setWasChecking] = useState(false);
  if (checking !== wasChecking) { setWasChecking(checking); if (!checking) { invalidate("knowledge"); invalidate("knowledge_versions"); } }

  async function recheck() {
    setErr(null);
    const r = await fetch("/api/knowledge/write", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ refresh: [k.id] }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("knowledge_jobs");
  }
  async function setCycle(v: string) {
    await must(sb().from("knowledge").update({ review_every_days: v ? Number(v) : null }).eq("id", k.id));
    invalidate("knowledge");
  }

  const next = nextCheck(k);
  const overdue = next && next.getTime() < Date.now();
  const shown = versions.find((v) => v.id === view);

  return (
    <div className="mb-3 space-y-2">
      <div className="flex flex-wrap items-center gap-2 text-[11px] text-gray-500">
        <span>{k.reviewed_at ? `Checked against sources ${day(k.reviewed_at)}` : "Not yet checked against sources"}</span>
        {next && <span className={overdue ? "font-semibold text-amber-700" : ""}>· next check {overdue ? "due now (queued within a day)" : day(next.toISOString())}</span>}
        {canEdit && (
          <select value={k.review_every_days ?? ""} onChange={(e) => setCycle(e.target.value)} className="input w-auto py-0 text-[11px]" title="How often the research agent re-checks this page">
            {CYCLES.map(([d, l]) => <option key={l} value={d ?? ""}>Re-check {l}</option>)}
          </select>
        )}
        {canEdit && (checking
          ? <span className="rounded bg-brand-50 px-2 py-0.5 text-brand-800">Re-checking against current sources… (takes a few minutes)</span>
          : <button onClick={recheck} className="text-brand-700 underline">Re-check now</button>)}
        {versions.length > 0 && (
          <select value={view ?? ""} onChange={(e) => setView(e.target.value || null)} className="input w-auto py-0 text-[11px]">
            <option value="">Earlier versions ({versions.length})</option>
            {versions.map((v) => <option key={v.id} value={v.id}>{day(v.saved_at)} · {people.find((p) => p.id === v.saved_by)?.full_name ?? "agent"}</option>)}
          </select>
        )}
      </div>
      {job?.status === "failed" && !checking && <p className="text-[11px] text-red-600">Last re-check did not finish: {job.error}</p>}
      {err && <p className="text-[11px] text-red-600">{err}</p>}
      {k.last_change_note && (
        <details className="rounded border border-amber-200 bg-amber-50/60 px-3 py-1.5 text-xs" open={!/no changes found/i.test(k.last_change_note)}>
          <summary className="cursor-pointer font-semibold text-amber-900">What the last re-check changed{k.reviewed_at ? ` (${day(k.reviewed_at)})` : ""}</summary>
          <div className="prose-hub mt-1" dangerouslySetInnerHTML={{ __html: renderMarkdown(k.last_change_note) }} />
        </details>
      )}
      {shown && (
        <div className="rounded border border-gray-200 bg-gray-50 p-3">
          <div className="mb-1 flex justify-between text-xs"><b>Version saved {day(shown.saved_at)}{shown.title !== k.title ? ` (titled "${shown.title}")` : ""}</b>
            <button onClick={() => setView(null)} className="underline">Close</button></div>
          <div className="prose-hub max-h-[28rem] overflow-y-auto text-sm" dangerouslySetInnerHTML={{ __html: renderMarkdown(shown.body) }} />
        </div>
      )}
    </div>
  );
}
