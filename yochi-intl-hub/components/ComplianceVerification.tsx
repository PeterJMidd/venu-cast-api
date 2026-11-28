"use client";

// Are the compliance dates right? Each market's obligations checked against the
// official rules and our entities' own facts, with accept / keep per finding.
import { Fragment, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { localDay } from "@/lib/format";

type Official = { frequency: string | null; next_due: string | null; owed_by?: "us" | "partner"; severity?: string; tracked?: string | null; due_rule: string | null; authority: string | null; entity_facts: string | null;
  source_url: string | null; quote: string | null; confidence: string | null; note: string | null };
type Finding = { id: string; obligation_id: string | null; title: string; kind: "match" | "difference" | "not_applicable" | "uncertain" | "internal" | "new" | "urgent";
  hub: { frequency: string; next_due: string | null } | null; official: Official; decision: string | null };
type Run = { id: string; market_id: string | null; status: string; findings: Finding[]; notes: string | null; error: string | null; created_at: string; finished_at: string | null };
type Ob = { id: string; market_id: string | null; needs_verification: boolean; verified_at: string | null };

const KIND: Record<Finding["kind"], { label: string; cls: string; accept?: string }> = {
  urgent: { label: "⚠ Needs attention", cls: "text-red-700 font-semibold", accept: "Raise as an issue" },
  difference: { label: "≠ Date or frequency wrong", cls: "text-red-600 font-semibold", accept: "Use the verified date" },
  new: { label: "+ Missing from the Hub", cls: "text-amber-700 font-semibold", accept: "Add it" },
  not_applicable: { label: "✗ Doesn't apply to us", cls: "text-amber-700 font-semibold", accept: "Retire it" },
  uncertain: { label: "? Could not confirm", cls: "text-gray-600", accept: "Use my date" },
  match: { label: "✓ Correct", cls: "text-emerald-700", accept: "Confirm" },
  internal: { label: "Internal routine", cls: "text-gray-500", accept: "Confirm" },
};
const ORDER: Finding["kind"][] = ["urgent", "difference", "new", "not_applicable", "uncertain", "match", "internal"];
const d = (s: string | null | undefined) => (s ? format(parseISO(s), "d MMM yyyy") : "—");

export default function ComplianceVerification() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin";
  const [open, setOpen] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [edits, setEdits] = useState<Record<string, { frequency?: string; next_due?: string; owed_by?: string }>>({});
  const [adjusting, setAdjusting] = useState<string | null>(null);
  const { data: runs = [] } = useQuery({
    queryKey: ["obligation_verifications"],
    queryFn: async () => (await must(sb().from("obligation_verifications").select("*").order("created_at", { ascending: false }).limit(200))) as Run[],
    refetchInterval: (q) => ((q.state.data as Run[] | undefined)?.some((r) => r.status === "running" || r.status === "queued") ? 10000 : false),
  });
  const { data: obs = [] } = useQuery({
    queryKey: ["obligations", "verify"],
    queryFn: async () => (await must(sb().from("obligations").select("id,market_id,needs_verification,verified_at").eq("is_active", true))) as Ob[],
  });
  const groups = [...new Set(obs.map((o) => o.market_id ?? "GRP"))]
    .map((k) => ({ key: k, market: markets.find((m) => m.id === k), obs: obs.filter((o) => (o.market_id ?? "GRP") === k) }))
    .sort((a, b) => (a.market?.name ?? "Group").localeCompare(b.market?.name ?? "Group"));
  const latest = (key: string) => runs.find((r) => (r.market_id ?? "GRP") === key);
  const unverified = obs.filter((o) => o.needs_verification).length;
  const pending = runs.filter((r, i) => runs.findIndex((x) => (x.market_id ?? "GRP") === (r.market_id ?? "GRP")) === i)
    .flatMap((r) => r.findings).filter((f) => !f.decision && ["urgent", "difference", "new", "not_applicable", "uncertain"].includes(f.kind) && !(f.kind === "urgent" && f.official.tracked)).length;
  const urgentOpen = runs.filter((r, i) => runs.findIndex((x) => (x.market_id ?? "GRP") === (r.market_id ?? "GRP")) === i)
    .flatMap((r) => r.findings).filter((f) => !f.decision && f.kind === "urgent" && !f.official.tracked).length;

  async function start(code: string) {
    setErr(null);
    const r = await fetch("/api/admin/compliance-verify", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ market: code }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("obligation_verifications");
  }
  async function decide(run: Run, f: Finding, decision: "accept" | "keep") {
    setErr(null); setBusy(f.id);
    const r = await fetch("/api/admin/compliance-verify/decide", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ run_id: run.id, finding_id: f.id, decision, edit: edits[f.id] ?? {} }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    setBusy(null);
    invalidate("obligation_verifications", "obligations", "compliance_events", "events", "actions", "register_counts");
  }

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-xs">
        <span className={unverified ? "font-semibold text-amber-700" : "text-emerald-700"}>{unverified} of {obs.length} obligations still to verify</span>
        {urgentOpen > 0 && <span className="font-semibold text-red-700">⚠ {urgentOpen} urgent problem{urgentOpen === 1 ? "" : "s"} found</span>}
        {pending > 0 && <span className="font-semibold text-red-600">{pending} finding{pending === 1 ? "" : "s"} waiting for a decision</span>}
        {admin && <button onClick={() => start("all")} className="btn-primary ml-auto py-1 text-[11px]">Check every market (2 at a time, ~5 min each)</button>}
      </div>
      {err && <p className="mb-2 text-sm text-red-600">{err}</p>}
      <table className="w-full text-xs">
        <thead><tr className="text-left text-gray-500"><th className="py-1">Market</th><th>Obligations</th><th>Verified</th><th>Last check</th><th>Findings</th><th /></tr></thead>
        <tbody className="divide-y divide-gray-100">{groups.map((g) => {
          const run = latest(g.key);
          const running = run?.status === "running" || run?.status === "queued";
          const counts = ORDER.map((k) => [k, run?.findings.filter((f) => f.kind === k).length ?? 0] as const).filter(([, n]) => n);
          const code = g.market?.code ?? "GRP";
          const isOpen = open === g.key && run?.status === "done";
          return (
            <Fragment key={g.key}>
              <tr className="align-top">
                <td className="py-1.5 font-medium">{g.market?.name ?? "Group-wide (Australia)"}</td>
                <td>{g.obs.length}</td>
                <td className={g.obs.every((o) => !o.needs_verification) ? "text-emerald-700" : ""}>{g.obs.filter((o) => !o.needs_verification).length} / {g.obs.length}</td>
                <td>{!run ? "never" : running ? <span className="text-brand-700">{run.status === "queued" ? "queued…" : "checking official sources…"}</span>
                  : run.status === "failed" ? <span className="text-red-600" title={run.error ?? ""}>failed</span> : d(localDay(run.finished_at ?? run.created_at))}</td>
                <td>{run?.status === "done" && counts.map(([k, n]) => <span key={k} className={`mr-2 ${KIND[k].cls}`}>{n} {KIND[k].label.replace(/^\S+ /, "").toLowerCase()}</span>)}</td>
                <td className="whitespace-nowrap text-right">
                  {run?.status === "done" && <button onClick={() => setOpen(isOpen ? null : g.key)} className="mr-2 text-brand-700 underline">{isOpen ? "Hide" : "Review"}</button>}
                  {admin && run?.status === "done" && run.findings.some((f) => !f.decision && ["new", "uncertain"].includes(f.kind) && (!f.official.next_due || !f.official.frequency)) &&
                    <button onClick={async () => { await fetch("/api/admin/compliance-verify/dates", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ run_id: run.id }) });
                      setErr("Finding the missing dates - this takes a few minutes; reopen the review afterwards."); }} className="btn-ghost mr-1 py-0 text-[11px]">Find missing dates</button>}
                  {admin && !running && <button onClick={() => start(code)} className="btn-ghost py-0 text-[11px]">{run ? "Check again" : "Check dates"}</button>}
                </td>
              </tr>
              {isOpen && run && (
                <tr><td colSpan={6} className="bg-gray-50 p-2">
                  {run.notes && <p className="mb-2 text-[11px] text-gray-600">{run.notes}</p>}
                  <div className="space-y-2">{[...run.findings].sort((a, b) => ORDER.indexOf(a.kind) - ORDER.indexOf(b.kind)).map((f) => {
                    const o = f.official;
                    return (
                      <div key={f.id} className="rounded border border-gray-200 bg-white p-2">
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div><span className={KIND[f.kind].cls}>{KIND[f.kind].label}</span> · <b>{f.title}</b>
                            {o.confidence && <span className="ml-1 text-[10px] text-gray-400">({o.confidence} confidence)</span>}</div>
                          {f.decision ? <span className="text-[10px] text-gray-500">{f.decision.replace(/ at .*/, "")}</span>
                            : admin && <span className="flex gap-1">
                              {KIND[f.kind].accept && !(f.kind === "urgent" && o.tracked) && (!["difference", "new", "uncertain"].includes(f.kind) || ((edits[f.id]?.next_due ?? (f.kind === "uncertain" ? null : o.next_due)) && (edits[f.id]?.frequency ?? o.frequency))) && <button disabled={busy === f.id} onClick={() => decide(run, f, "accept")} className="btn-primary py-0 text-[11px]">{KIND[f.kind].accept}</button>}
                              {f.kind !== "internal" && <button disabled={busy === f.id} onClick={() => decide(run, f, "keep")} className="btn-ghost py-0 text-[11px]">{f.kind === "match" ? "Confirm" : f.kind === "urgent" ? "Dismiss" : "Keep the Hub's"}</button>}
                              {["difference", "new", "uncertain"].includes(f.kind) && <button onClick={() => setAdjusting(adjusting === f.id ? null : f.id)} className="btn-ghost py-0 text-[11px]">Adjust</button>}
                            </span>}
                        </div>
                        {f.kind === "urgent" ? (
                          <div className="mt-1 text-[11px] text-gray-700">
                            <span className={`mr-2 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${o.severity === "critical" ? "bg-red-100 text-red-800" : o.severity === "high" ? "bg-amber-100 text-amber-800" : "bg-gray-100 text-gray-700"}`}>{o.severity}</span>
                            {o.next_due && <span className="mr-2">act by {d(o.next_due)}</span>}
                            {o.tracked && <span className="text-emerald-700">already in the issues log: &ldquo;{o.tracked}&rdquo;</span>}
                          </div>
                        ) : (
                        <div className="mt-1 grid gap-x-4 text-[11px] text-gray-700 sm:grid-cols-2">
                          <div>Hub: {f.hub ? `${f.hub.frequency}, next ${d(f.hub.next_due)}` : "not in the Hub"}</div>
                          <div>Verified: {o.frequency ?? "?"}, next {d(o.next_due)}{o.authority ? ` · ${o.authority}` : ""}</div>
                        </div>
                        )}
                        {(adjusting === f.id && !f.decision) && (
                          <div className="mt-1 flex flex-wrap items-center gap-2 rounded bg-brand-50/50 p-1.5 text-[11px]">
                            <span className="text-gray-600">Accept as:</span>
                            <select value={edits[f.id]?.frequency ?? o.frequency ?? ""} onChange={(e) => setEdits({ ...edits, [f.id]: { ...edits[f.id], frequency: e.target.value } })} className="input w-auto py-0 text-[11px]">
                              <option value="">frequency…</option>{["once", "weekly", "monthly", "quarterly", "half_yearly", "annual"].map((x) => <option key={x} value={x}>{x.replace("_", "-")}</option>)}
                            </select>
                            <span>next due</span>
                            <input type="date" value={edits[f.id]?.next_due ?? (f.kind === "uncertain" ? "" : o.next_due ?? "")} onChange={(e) => setEdits({ ...edits, [f.id]: { ...edits[f.id], next_due: e.target.value } })} className="input w-auto py-0 text-[11px]" />
                            <select value={edits[f.id]?.owed_by ?? o.owed_by ?? "us"} onChange={(e) => setEdits({ ...edits, [f.id]: { ...edits[f.id], owed_by: e.target.value } })} className="input w-auto py-0 text-[11px]">
                              <option value="us">we lodge / do it</option><option value="partner">partner owes it to us</option>
                            </select>
                          </div>
                        )}
                        {o.due_rule && <div className="mt-1 text-[11px]"><span className="text-gray-500">Rule:</span> {o.due_rule}</div>}
                        {o.entity_facts && <div className="text-[11px]"><span className="text-gray-500">Our facts:</span> {o.entity_facts}</div>}
                        {o.quote && <blockquote className="mt-1 border-l-2 border-gray-300 pl-2 text-[11px] italic text-gray-600">{o.quote}</blockquote>}
                        <div className="mt-1 flex flex-wrap gap-3 text-[11px]">
                          {o.source_url && /^https?:\/\//.test(o.source_url) && <a href={o.source_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">Source</a>}
                          {o.note && <span className="text-gray-500">{o.note}</span>}
                        </div>
                      </div>
                    );
                  })}</div>
                </td></tr>
              )}
            </Fragment>
          );
        })}</tbody>
      </table>
      <p className="mt-2 text-[11px] text-gray-400">The research agent checks each deadline against the authority&rsquo;s own rules and our entity&rsquo;s facts (year end, registration dates, filing frequency assigned to us). Accepting a correction re-dates the calendar; a deadline that already has a task keeps it, moved to the new date with a comment saying why. Nothing changes until someone accepts.</p>
    </div>
  );
}
