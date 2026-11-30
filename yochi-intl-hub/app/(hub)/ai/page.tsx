"use client";

// AI spend: what the Hub's AI costs (every Claude call is metered - lib/ai.ts), against the daily cap, with the controls
// to pause it, resume it and set the cap. Admin only.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";

type Job = { job: string; label: string; calls: number; cost: number; input: number; output: number; models: string[] };
type Spend = { total: number; calls: number; failed: number; limitAt: string | null; jobs: Job[] };
type Data = {
  gate: { paused: boolean; cap: number; spent_today: number } | null; hold: string | null; daily_cap: number; cap_today: number | null; pause_note: string | null;
  days: { day: string; cost: number; calls: number }[]; today: Spend; yesterday: Spend;
};
const usd = (n: number) => `US$${n < 100 ? n.toFixed(2) : Math.round(n).toLocaleString("en-AU")}`;
const tok = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : `${Math.round(n / 1000)}k`);
const MODEL: Record<string, string> = { "claude-opus-5-5": "Opus", "claude-sonnet-5-5": "Sonnet", "claude-haiku-5-5": "Haiku" };
const dayLabel = (d: string) => new Date(`${d}T12:00:00`).toLocaleDateString("en-AU", { weekday: "short", day: "numeric", month: "short" });

export default function AiSpendPage() {
  const { data: me } = useMe();
  const { data, isLoading, refetch } = useQuery({
    queryKey: ["ai_spend"],
    enabled: me?.role === "admin",
    refetchInterval: 60_000,
    queryFn: async () => { const r = await fetch("/api/admin/ai"); if (!r.ok) throw new Error(`Error ${r.status}`); return (await r.json()) as Data; },
  });
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [cap, setCap] = useState("");
  const [capToday, setCapToday] = useState("");
  async function post(body: Record<string, unknown>) {
    setBusy(true); setMsg("");
    const r = await fetch("/api/admin/ai", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    setMsg(r.ok ? `${j.note}. Takes effect within a minute.` : j.error ?? `Error ${r.status}`);
    setBusy(false); setCap(""); setCapToday(""); refetch();
  }
  if (me && me.role !== "admin") return <Empty>AI spend is for Hub admins.</Empty>;
  if (isLoading || !data) return <p className="text-sm text-gray-500">Loading…</p>;

  const g = data.gate;
  const pct = g && g.cap > 0 ? Math.min(100, Math.round((g.spent_today / g.cap) * 100)) : 0;
  const maxDay = Math.max(g?.cap ?? 0, ...data.days.map((d) => d.cost), 1);
  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">AI spend</h1>
        <p className="mt-1 max-w-3xl text-sm text-gray-600">What the Hub&apos;s AI costs. Every call is metered: which job made it, the model and the tokens, priced at the published rates (an estimate; the Anthropic invoice is the final figure). Once a day&apos;s spend reaches the cap, the AI holds until midnight Melbourne and email waits in the drop folder.</p>
      </div>

      <div className={`rounded border px-3 py-2 text-sm ${data.hold ? "border-amber-200 bg-amber-50 text-amber-900" : "border-emerald-200 bg-emerald-50 text-emerald-900"}`}>
        {data.hold === "paused" ? <>The AI is <b>paused</b>{data.pause_note ? ` (${data.pause_note})` : ""}: email triage, document reviews, task agents, the morning steps and the 7am update are on hold.</>
          : data.hold ? <>The AI is <b>on hold</b>: {data.hold}. It resumes at midnight Melbourne, or raise today&apos;s cap below.</>
          : <>The AI is <b>running</b>.</>}
      </div>

      <Section title="Today">
        <div className="flex flex-wrap items-end gap-6">
          <div>
            <div className="text-3xl font-semibold tabular-nums">{usd(g?.spent_today ?? 0)}</div>
            <div className="text-xs text-gray-500">{g && g.cap > 0 ? `of ${usd(g.cap)} ${data.cap_today !== null ? "(raised for today)" : "daily cap"}` : "no daily cap"} · {data.today.calls} calls{data.today.failed ? ` · ${data.today.failed} failed` : ""}</div>
          </div>
          {g && g.cap > 0 && (
            <div className="min-w-[200px] flex-1">
              <div className="h-2 w-full overflow-hidden rounded bg-gray-200" role="meter" aria-valuemin={0} aria-valuemax={g.cap} aria-valuenow={g.spent_today} aria-label="Today's spend against the cap">
                <div className={`h-full rounded ${pct >= 100 ? "bg-red-600" : pct >= 80 ? "bg-amber-500" : "bg-brand-600"}`} style={{ width: `${pct}%` }} />
              </div>
              <div className="mt-0.5 text-[11px] text-gray-500">{pct}% of the cap used</div>
            </div>
          )}
        </div>
      </Section>

      <Section title="Controls">
        <div className="flex flex-wrap items-end gap-4 text-sm">
          {g?.paused
            ? <button disabled={busy} onClick={() => post({ pause: false })} className="btn-primary">Resume the AI</button>
            : <button disabled={busy} onClick={() => { if (confirm("Pause all of the Hub's AI? Email triage, document reviews, task agents, the morning steps and the 7am update stop until you resume.")) post({ pause: true }); }} className="btn-ghost text-red-700">Pause the AI</button>}
          <label className="flex flex-col text-xs text-gray-600">Daily cap (US$, 0 = none; now {usd(data.daily_cap)})
            <span className="mt-0.5 flex gap-1"><input value={cap} onChange={(e) => setCap(e.target.value)} inputMode="decimal" className="input w-24" placeholder={String(data.daily_cap)} />
              <button disabled={busy || cap === ""} onClick={() => post({ daily_cap: Number(cap) })} className="btn-ghost">Set</button></span>
          </label>
          <label className="flex flex-col text-xs text-gray-600">Today only (US$; back to the daily cap at midnight)
            <span className="mt-0.5 flex gap-1"><input value={capToday} onChange={(e) => setCapToday(e.target.value)} inputMode="decimal" className="input w-24" placeholder={data.cap_today !== null ? String(data.cap_today) : ""} />
              <button disabled={busy || capToday === ""} onClick={() => post({ cap_today: Number(capToday) })} className="btn-ghost">Set</button>
              {data.cap_today !== null && <button disabled={busy} onClick={() => post({ cap_today: null })} className="btn-ghost">Clear</button>}</span>
          </label>
        </div>
        {msg && <p className="mt-2 text-xs text-gray-600">{msg}</p>}
      </Section>

      <Section title="Last 14 days">
        {data.days.some((d) => d.calls) ? (
          <>
            <div className="flex h-40 items-end gap-2 border-b border-gray-300" aria-hidden>
              {data.days.map((d) => (
                <div key={d.day} className="group relative flex h-full flex-1 items-end">
                  <div className={`mx-auto w-full max-w-[28px] rounded-t ${g && g.cap > 0 && d.cost >= g.cap ? "bg-amber-500" : "bg-brand-600"}`} style={{ height: d.cost > 0 ? `${Math.max(1, (d.cost / maxDay) * 100)}%` : "0" }} />
                  <div className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden -translate-x-1/2 whitespace-nowrap rounded bg-gray-900 px-2 py-1 text-[11px] text-white group-hover:block">{dayLabel(d.day)}: {usd(d.cost)} · {d.calls} calls</div>
                </div>
              ))}
            </div>
            <div className="mt-1 flex gap-1 text-[10px] text-gray-500" aria-hidden>{data.days.map((d) => <span key={d.day} className="flex-1 truncate text-center">{d.day.slice(8)}</span>)}</div>
            <table className="mt-3 w-full text-sm">
              <caption className="sr-only">AI spend by day</caption>
              <thead><tr className="text-left text-xs text-gray-500"><th className="font-medium">Day</th><th className="text-right font-medium">Spend</th><th className="text-right font-medium">Calls</th></tr></thead>
              <tbody className="divide-y divide-gray-100">{data.days.filter((d) => d.calls).reverse().map((d) => <tr key={d.day}><td className="py-1">{dayLabel(d.day)}</td><td className="text-right tabular-nums">{usd(d.cost)}</td><td className="text-right tabular-nums">{d.calls}</td></tr>)}</tbody>
            </table>
          </>
        ) : <p className="text-sm text-gray-500">No AI calls recorded yet.</p>}
      </Section>

      {(["today", "yesterday"] as const).map((k) => (
        <Section key={k} title={`By job ${k} (${usd(data[k].total)})`}>
          {data[k].jobs.length ? (
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-gray-500"><th className="font-medium">Job</th><th className="font-medium">Model</th><th className="text-right font-medium">Calls</th><th className="text-right font-medium">Tokens in / out</th><th className="text-right font-medium">Spend</th></tr></thead>
              <tbody className="divide-y divide-gray-100">
                {data[k].jobs.map((j) => (
                  <tr key={j.job}><td className="py-1">{j.label}</td><td className="text-gray-600">{j.models.map((m) => MODEL[m] ?? m).join(", ")}</td><td className="text-right tabular-nums">{j.calls}</td><td className="text-right tabular-nums text-gray-600">{tok(j.input)} / {tok(j.output)}</td><td className="text-right font-medium tabular-nums">{usd(j.cost)}</td></tr>
                ))}
              </tbody>
            </table>
          ) : <p className="text-sm text-gray-500">No AI calls.</p>}
        </Section>
      ))}
    </div>
  );
}
