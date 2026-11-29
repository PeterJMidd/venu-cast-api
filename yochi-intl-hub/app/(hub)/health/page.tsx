"use client";

// Health: is the Hub's unattended work running? Every scheduled job against its cadence, the queues that should
// drain, the morning outputs that should exist and the email feed. Problems also appear in the 7am update.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";

type Check = { area: string; name: string; status: "ok" | "warn" | "fail"; detail: string };
const DOT: Record<string, string> = { ok: "bg-emerald-500", warn: "bg-amber-500", fail: "bg-red-600" };
const WORD: Record<string, string> = { ok: "OK", warn: "Check", fail: "Problem" };
type Step = { id: number; run_date: string; step: string; label: string; status: string; attempts: number; started_at: string | null; finished_at: string | null; error: string | null; stats: Record<string, unknown> | null };
const STEP_DOT: Record<string, string> = { done: "bg-emerald-500", running: "bg-sky-500 animate-pulse", pending: "bg-gray-300", failed: "bg-red-600", skipped: "bg-amber-500" };
const STEP_WORD: Record<string, string> = { done: "Done", running: "Running", pending: "Waiting", failed: "Failed", skipped: "Skipped" };
const time = (t: string | null) => (t ? new Date(t).toLocaleTimeString("en-AU", { timeZone: "Australia/Melbourne", hour: "numeric", minute: "2-digit" }) : "");
const secs = (a: string | null, b: string | null) => (a && b ? Math.max(1, Math.round((Date.parse(b) - Date.parse(a)) / 1000)) : null);
const statText = (st: Record<string, unknown> | null) => (st ? Object.entries(st).filter(([, v]) => typeof v === "number" || typeof v === "string").map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(", ") : "");

export default function HealthPage() {
  const { data: me } = useMe();
  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ["health"],
    enabled: me?.role === "admin",
    refetchInterval: 60_000,
    queryFn: async () => { const r = await fetch("/api/admin/health"); if (!r.ok) throw new Error(`Error ${r.status}`); return (await r.json()) as { checks: Check[]; steps: Step[] }; },
  });
  const [busy, setBusy] = useState<number | null>(null);
  const [err, setErr] = useState("");
  const rerun = async (id: number) => {
    setBusy(id); setErr("");
    const r = await fetch("/api/admin/health", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ rerun: id }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    setBusy(null); refetch();
  };
  if (me && me.role !== "admin") return <Empty>Health is for Hub admins.</Empty>;
  const checks = data?.checks ?? [];
  const steps = data?.steps ?? [];
  const bad = checks.filter((c) => c.status !== "ok");
  const areas = [...new Set(checks.map((c) => c.area))];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Health</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">Whether the Hub&apos;s unattended work is running: each scheduled job against how often it should run, queues that should drain, the morning outputs and the email feed. Anything amber or red is also in the 7am update.</p>
        </div>
        <button onClick={() => refetch()} disabled={isFetching} className="btn-ghost">{isFetching ? "Checking…" : "Check again"}</button>
      </div>
      {isLoading ? <p className="text-sm text-gray-500">Checking…</p> : (
        <>
          <p className={`rounded border px-3 py-2 text-sm ${bad.some((c) => c.status === "fail") ? "border-red-200 bg-red-50 text-red-900" : bad.length ? "border-amber-200 bg-amber-50 text-amber-900" : "border-emerald-200 bg-emerald-50 text-emerald-900"}`}>
            {bad.length ? `${bad.length} thing${bad.length === 1 ? "" : "s"} to look at: ${bad.map((c) => c.name).join(", ")}.` : "Everything is running."}
          </p>
          {areas.map((a) => (
            <Section key={a} title={a}>
              <ul className="divide-y divide-gray-100 text-sm">
                {checks.filter((c) => c.area === a).map((c) => (
                  <li key={c.name} className="flex flex-wrap items-baseline gap-2 py-1.5">
                    <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${DOT[c.status]}`} aria-hidden />
                    <span className="w-16 shrink-0 text-xs font-medium text-gray-600">{WORD[c.status]}</span>
                    <span className="min-w-0 flex-1 font-medium">{c.name}</span>
                    <span className="text-xs text-gray-600">{c.detail}</span>
                  </li>
                ))}
              </ul>
            </Section>
          ))}
          {steps.length > 0 && (
            <Section title={`Morning steps (${steps[0].run_date})`}>
              <p className="mb-2 text-xs text-gray-600">The morning job queues its heavy work as steps; a runner works through them in order every 5 minutes, so no single run hits the time limit. A failed step can be run again.</p>
              <ul className="divide-y divide-gray-100 text-sm">
                {steps.map((s) => (
                  <li key={s.id} className="flex flex-wrap items-baseline gap-2 py-1.5">
                    <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${STEP_DOT[s.status] ?? "bg-gray-300"}`} aria-hidden />
                    <span className="w-16 shrink-0 text-xs font-medium text-gray-600">{STEP_WORD[s.status] ?? s.status}</span>
                    <span className="min-w-0 flex-1 font-medium">{s.label}</span>
                    <span className="text-xs text-gray-600">
                      {s.status === "done" ? `${time(s.finished_at)} · ${secs(s.started_at, s.finished_at)}s${statText(s.stats) ? ` · ${statText(s.stats)}` : ""}`
                        : s.status === "running" ? `since ${time(s.started_at)}${s.attempts > 1 ? " (second try)" : ""}`
                        : s.error ? s.error.slice(0, 160) : ""}
                    </span>
                    {(s.status === "failed" || s.status === "skipped") && (
                      <button onClick={() => rerun(s.id)} disabled={busy === s.id} className="btn-ghost text-xs">{busy === s.id ? "Queuing…" : "Run again"}</button>
                    )}
                  </li>
                ))}
              </ul>
              {err && <p className="mt-2 text-xs text-red-700">{err}</p>}
            </Section>
          )}
        </>
      )}
    </div>
  );
}
