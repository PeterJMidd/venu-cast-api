"use client";

// Withholding tax deducted by partners, with certificate and claim status per credit note.
import { Fragment, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty } from "./ui";
import { certificateDue } from "@/lib/whtdates";

type Item = { credit_note: string; market_id: string | null; txn_date: string; period: string | null; outlet: string | null; description: string | null;
  amount_aud: number; amount_ccy: number | null; currency: string | null; income_year: string; certificate_status: "missing" | "requested" | "received";
  certificate_url: string | null; certificate_ref: string | null; claimed: boolean; note: string | null; updated_by: string | null;
  suggestion: { url: string | null; title: string | null; reference: string | null; confidence: string; reason: string } | null };
type Search = { id: string; status: string; found: number; notes: string | null; error: string | null; created_at: string };

const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");
const CERT: Record<string, string> = { missing: "Missing", requested: "Requested", received: "On file" };

export default function WhtRegister() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin";
  const [edit, setEdit] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { data: items = [] } = useQuery({
    queryKey: ["wht_items"],
    queryFn: async () => (await must(sb().from("wht_items").select("*").order("txn_date", { ascending: false }))) as Item[],
  });

  async function post(body: Record<string, unknown>) {
    setErr(null);
    const r = await fetch("/api/admin/wht", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("wht_items", "issues");
  }
  async function refresh() { setBusy(true); await post({}); setBusy(false); }
  const { data: search } = useQuery({
    queryKey: ["wht_searches"],
    enabled: admin,
    queryFn: async () => ((await must(sb().from("wht_searches").select("*").order("created_at", { ascending: false }).limit(1))) as Search[])[0] ?? null,
    refetchInterval: (q) => ((q.state.data as Search | null | undefined)?.status === "running" ? 6000 : false),
  });
  const [wasRunning, setWasRunning] = useState(false);
  if (search?.status === "running" && !wasRunning) setWasRunning(true);
  if (search && search.status !== "running" && wasRunning) { setWasRunning(false); invalidate("wht_items"); }
  async function find() {
    setErr(null);
    const r = await fetch("/api/admin/wht/find", { method: "POST" });
    if (!r.ok) setErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("wht_searches");
  }

  const years = [...new Set(items.map((i) => i.income_year))].sort().reverse();
  const todayS = new Date().toISOString().slice(0, 10);
  const old = (i: Item) => certificateDue(i.txn_date) < todayS;
  return (
    <div>
      {err && <p className="mb-2 text-sm text-red-600">{err}</p>}
      <div className="mb-3 grid gap-3 md:grid-cols-4">
        {years.slice(0, 1).flatMap((fy) => {
          const y = items.filter((i) => i.income_year === fy);
          const sum = (l: Item[]) => l.reduce((a, i) => a + Number(i.amount_aud), 0);
          const noCert = y.filter((i) => i.certificate_status !== "received");
          const unclaimed = y.filter((i) => !i.claimed);
          return [
            [`${fy} withholding tax deducted`, `AUD ${n0(sum(y))}`, `${y.length} deductions`, ""],
            ["Certificates on file", `${y.length - noCert.length} of ${y.length}`, noCert.length ? `AUD ${n0(sum(noCert))} without one` : "all received", noCert.some(old) ? "text-red-600" : ""],
            ["Not yet claimed (FITO)", `AUD ${n0(sum(unclaimed))}`, "cannot be carried forward", unclaimed.length ? "text-amber-700" : ""],
          ].map(([l, v, sub, c]) => (
            <div key={l} className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">{l}</div><div className={`mt-1 text-2xl font-bold ${c}`}>{v}</div><div className="text-[11px] text-gray-500">{sub}</div></div>
          ));
        })}
        {admin && (
          <div className="flex flex-col items-end justify-end gap-1">
            <div className="flex gap-2">
              <button onClick={find} disabled={search?.status === "running"} className="btn-primary">{search?.status === "running" ? "Searching… (2–5 min)" : "Look for certificates"}</button>
              <button onClick={refresh} disabled={busy} className="btn-ghost">{busy ? "Refreshing…" : "Refresh from Xero"}</button>
            </div>
            {search && search.status !== "running" && <div className="max-w-xs text-right text-[11px] text-gray-500">
              Last search {new Date(search.created_at).toLocaleDateString("en-AU")}: {search.status === "failed" ? `failed (${search.error})` : `${search.found} suggestion${search.found === 1 ? "" : "s"}`}</div>}
          </div>
        )}
      </div>
      {items.length === 0 ? <Empty>No withholding tax deductions found in Yochi IP&rsquo;s Xero.</Empty> : (
        <table className="w-full text-xs">
          <thead><tr className="text-left text-gray-500"><th className="py-1">Credit note</th><th>Market</th><th>Royalty month</th><th>Store</th><th className="text-right">Withheld</th><th className="text-right">AUD</th><th>Year</th><th>Certificate</th><th>Claimed</th><th /></tr></thead>
          <tbody className="divide-y divide-gray-100">{items.map((i) => (
            <Fragment key={i.credit_note}>
              <tr className="align-top">
                <td className="py-1.5">{i.credit_note}<div className="text-[10px] text-gray-400">{i.txn_date}</div></td>
                <td>{markets.find((m) => m.id === i.market_id)?.code ?? "—"}</td>
                <td>{i.period?.slice(0, 7) ?? "—"}</td>
                <td>{i.outlet ?? "—"}</td>
                <td className="text-right tabular-nums">{i.currency} {i.amount_ccy != null ? n0(i.amount_ccy) : "—"}</td>
                <td className="text-right tabular-nums">{n0(i.amount_aud)}</td>
                <td>{i.income_year}</td>
                <td>{i.certificate_status === "received"
                  ? <span className="text-emerald-700">✓ {i.certificate_url ? <a href={i.certificate_url} target="_blank" rel="noreferrer" className="underline">On file</a> : "On file"}{i.certificate_ref ? ` · ${i.certificate_ref}` : ""}</span>
                  : <span className={old(i) ? "font-semibold text-red-600" : "text-amber-700"}>{CERT[i.certificate_status]}<span className="block text-[10px] font-normal text-gray-500">due {certificateDue(i.txn_date)}</span></span>}</td>
                <td>{admin ? <input type="checkbox" checked={i.claimed} onChange={(e) => post({ credit_note: i.credit_note, claimed: e.target.checked })} /> : i.claimed ? "✓" : "—"}</td>
                <td className="text-right">{admin && <button onClick={() => setEdit(edit === i.credit_note ? null : i.credit_note)} className="text-brand-700 underline">{edit === i.credit_note ? "Close" : "Certificate"}</button>}</td>
              </tr>
              {i.suggestion && i.certificate_status !== "received" && (
                <tr className="bg-brand-50/40"><td colSpan={10} className="px-2 py-1.5">
                  <span className="mr-2 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-brand-700">Suggested ({i.suggestion.confidence})</span>
                  {i.suggestion.url ? <a href={i.suggestion.url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{i.suggestion.title ?? "Open"}</a> : <span>{i.suggestion.title}</span>}
                  <span className="ml-2 text-gray-600">{i.suggestion.reason}</span>
                  {admin && <span className="ml-3 inline-flex gap-1">
                    <button onClick={() => post({ credit_note: i.credit_note, suggestion: "accept" })} className="btn-primary py-0 text-[11px]">Use it</button>
                    <button onClick={() => post({ credit_note: i.credit_note, suggestion: "dismiss" })} className="btn-ghost py-0 text-[11px]">Not it</button>
                  </span>}
                </td></tr>
              )}
              {edit === i.credit_note && (
                <tr><td colSpan={10} className="bg-gray-50 p-3">
                  <form className="grid gap-2 md:grid-cols-5" onSubmit={(e) => {
                    e.preventDefault();
                    const f = new FormData(e.currentTarget);
                    post({ credit_note: i.credit_note, certificate_status: f.get("status"), certificate_url: f.get("url"), certificate_ref: f.get("ref"), note: f.get("note") }).then(() => setEdit(null));
                  }}>
                    <select name="status" defaultValue={i.certificate_status} className="input text-xs"><option value="missing">Missing</option><option value="requested">Requested from partner</option><option value="received">Received / on file</option></select>
                    <input name="url" defaultValue={i.certificate_url ?? ""} placeholder="SharePoint link to the certificate" className="input text-xs md:col-span-2" />
                    <input name="ref" defaultValue={i.certificate_ref ?? ""} placeholder="Reference (e.g. S45 ack no.)" className="input text-xs" />
                    <button className="btn-primary justify-center text-xs">Save</button>
                    <input name="note" defaultValue={i.note ?? ""} placeholder="Note" className="input text-xs md:col-span-5" />
                  </form>
                  {i.description && <p className="mt-1 text-[10px] text-gray-500">{i.description}</p>}
                  {i.updated_by && <p className="text-[10px] text-gray-400">Last changed by {i.updated_by}</p>}
                </td></tr>
              )}
            </Fragment>
          ))}</tbody>
        </table>
      )}
      <p className="mt-2 text-[11px] text-gray-400">From Yochi IP&rsquo;s Xero, account 835 Withholding Tax Receivable, refreshed daily. Certificates still missing after the filing date (15th of the second month after the deduction, plus 14 days) are raised as issues, and unclaimed credits for the current year from 1 May. Royalty income is assessable, so these credits count towards the foreign income tax offset; they are lost if not claimed in the same year.</p>
    </div>
  );
}
