"use client";

// Fee terms checked against the executed agreements, with accept / keep per finding.
import { Fragment, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty } from "./ui";

type Terms = { rate_pct?: number | null; amount?: number | null; currency?: string | null; basis?: string | null; frequency?: string | null; due_rule?: string | null } | null;
type Finding = { id: string; fee_type: string; kind: "match" | "difference" | "new" | "missing"; hub: Terms & { id?: string }; agreement: Terms; clause: string | null; quote: string | null; decision: string | null };
type Run = { id: string; market_id: string; status: string; document_title: string | null; document_url: string | null; executed: boolean | null; findings: Finding[]; notes: string | null; error: string | null; created_at: string };

const KIND: Record<string, { label: string; cls: string }> = {
  match: { label: "✓ Matches", cls: "text-emerald-700" },
  difference: { label: "≠ Different", cls: "text-red-600 font-semibold" },
  new: { label: "+ In agreement, not in Hub", cls: "text-amber-700 font-semibold" },
  missing: { label: "? In Hub, not found in agreement", cls: "text-amber-700" },
};
const fmt = (t: Terms) => !t ? "—" : [
  t.rate_pct != null ? `${t.rate_pct}%` : null, t.amount != null ? `${t.currency ?? ""} ${Number(t.amount).toLocaleString()}`.trim() : null,
  t.basis, t.frequency, t.due_rule].filter(Boolean).join(" · ") || "—";

export default function FeeVerification() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin";
  const [open, setOpen] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { data: runs = [] } = useQuery({
    queryKey: ["fee_verifications"],
    queryFn: async () => (await must(sb().from("fee_verifications").select("*").order("created_at", { ascending: false }).limit(200))) as Run[],
    refetchInterval: (q) => ((q.state.data as Run[] | undefined)?.some((r) => r.status === "running") ? 6000 : false),
  });
  const { data: feeMarkets = [] } = useQuery({
    queryKey: ["fee_terms", "markets"],
    queryFn: async () => [...new Set(((await must(sb().from("fee_terms").select("market_id"))) as { market_id: string }[]).map((x) => x.market_id))],
  });
  const latest = (mid: string) => runs.find((r) => r.market_id === mid);

  async function start(code: string) {
    setErr(null);
    const r = await fetch("/api/admin/fee-verify", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ market: code }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("fee_verifications");
  }
  async function decide(run: Run, f: Finding, decision: "accept" | "keep") {
    const r = await fetch("/api/admin/fee-verify/decide", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ run_id: run.id, finding_id: f.id, decision }) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("fee_verifications", "fees", "fee_terms");
  }

  const rows = markets.filter((m) => feeMarkets.includes(m.id));
  if (!rows.length) return <Empty>No fee terms recorded yet.</Empty>;
  return (
    <div>
      {err && <p className="mb-2 text-sm text-red-600">{err}</p>}
      <table className="w-full text-sm">
        <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Market</th><th>Agreement read</th><th>Result</th><th /></tr></thead>
        <tbody className="divide-y divide-gray-100">{rows.map((m) => {
          const r = latest(m.id);
          const counts = r?.findings.reduce((a, f) => ({ ...a, [f.kind]: (a[f.kind] ?? 0) + 1 }), {} as Record<string, number>) ?? {};
          const pending = r?.findings.filter((f) => f.kind !== "match" && !f.decision).length ?? 0;
          return (
            <Fragment key={m.id}>
              <tr>
                <td className="py-2 font-medium">{m.name}</td>
                <td className="max-w-xs text-xs">
                  {!r ? <span className="text-gray-400">Not checked</span> : r.status === "running" ? <span className="animate-pulse text-brand-700">Reading agreements… (2–5 min)</span>
                    : r.status === "failed" ? <span className="text-red-600">Failed: {r.error}</span>
                    : <>{r.document_url ? <a href={r.document_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{r.document_title ?? "Agreement"}</a> : r.document_title ?? "No agreement found"}
                        {r.executed === false && <span className="ml-1 rounded bg-amber-100 px-1 text-[10px] text-amber-800">draft / unsigned</span>}</>}
                </td>
                <td className="text-xs">
                  {r?.status === "done" && <>
                    {counts.match ? <span className="mr-2 text-emerald-700">✓ {counts.match} match</span> : null}
                    {counts.difference ? <span className="mr-2 font-semibold text-red-600">≠ {counts.difference} different</span> : null}
                    {counts.new ? <span className="mr-2 text-amber-700">+ {counts.new} new</span> : null}
                    {counts.missing ? <span className="mr-2 text-amber-700">? {counts.missing} not found</span> : null}
                    {pending > 0 && <span className="text-gray-500">({pending} to decide)</span>}
                  </>}
                </td>
                <td className="whitespace-nowrap text-right">
                  {r?.status === "done" && <button onClick={() => setOpen(open === m.id ? null : m.id)} className="mr-2 text-xs text-brand-700 underline">{open === m.id ? "Hide" : "Review"}</button>}
                  {admin && r?.status !== "running" && <button onClick={() => start(m.code)} className="btn-ghost py-1 text-xs">{r ? "Re-check" : "Check agreement"}</button>}
                </td>
              </tr>
              {open === m.id && r && (
                <tr><td colSpan={4} className="bg-gray-50 p-3">
                  {r.notes && <p className="mb-2 text-xs text-gray-600">{r.notes}</p>}
                  <table className="w-full text-xs">
                    <thead><tr className="text-left text-gray-500"><th className="py-1">Fee</th><th>Hub</th><th>Agreement</th><th>Clause</th><th>Result</th><th /></tr></thead>
                    <tbody className="divide-y divide-gray-200">{r.findings.map((f) => (
                      <tr key={f.id} className="align-top">
                        <td className="py-1.5 capitalize">{f.fee_type.replace("_", " ")}</td>
                        <td>{fmt(f.hub)}</td>
                        <td>{fmt(f.agreement)}</td>
                        <td className="max-w-xs">{f.clause && <div className="font-semibold">{f.clause}</div>}{f.quote && <div className="italic text-gray-600">&ldquo;{f.quote.slice(0, 260)}{f.quote.length > 260 ? "…" : ""}&rdquo;</div>}</td>
                        <td className={KIND[f.kind].cls}>{KIND[f.kind].label}</td>
                        <td className="whitespace-nowrap text-right">
                          {f.decision ? <span className="text-gray-500">{f.decision.split(" by ")[0] === "accept" ? "Agreement accepted" : "Hub kept"}</span>
                            : admin && (f.kind === "match"
                              ? <button onClick={() => decide(r, f, "keep")} className="btn-ghost py-0.5 text-[11px]">Mark verified</button>
                              : <span className="flex justify-end gap-1">
                                  {f.agreement && <button onClick={() => decide(r, f, "accept")} className="btn-primary py-0.5 text-[11px]">Use agreement</button>}
                                  <button onClick={() => decide(r, f, "keep")} className="btn-ghost py-0.5 text-[11px]">Keep Hub</button>
                                </span>)}
                        </td>
                      </tr>
                    ))}</tbody>
                  </table>
                </td></tr>
              )}
            </Fragment>
          );
        })}</tbody>
      </table>
      <p className="mt-2 text-[11px] text-gray-400">The agent searches SharePoint for each market&rsquo;s executed agreement, reads it and compares every fee with the Hub. Nothing changes until an admin accepts it; accepted terms are marked verified with the clause and wording. Legal interpretation remains for the advisers.</p>
    </div>
  );
}
