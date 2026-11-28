"use client";

// Overdue partner invoices (fees and royalties): days late from the agreement's due
// date, interest accrued under the agreement, and a chase task + email draft.
// Interest is only calculated on late-payment terms a person has confirmed.
import Link from "next/link";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty } from "./ui";

type Terms = { market_id: string; status: string; rate_pct: number | null; rate_basis: string | null; compounding: string | null; royalty_due_day: number | null;
  fee_due_rule: string | null; clause_ref: string | null; quote: string | null; document_title: string | null; document_url: string | null; notes: string | null;
  error: string | null; searched_at: string | null; confirmed_by: string | null };
type Inv = { invoice_number: string; market_id: string; kind: string; description: string | null; currency: string | null; outstanding: number; due_date: string | null;
  contract_due_date: string | null; days_late: number | null; interest_accrued: number | null; interest_note: string | null; chase_action_id: string | null };

const money = (c: string | null, v: number) => `${c ?? ""} ${Number(v).toLocaleString("en-AU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`.trim();
const d = (s: string | null) => (s ? format(parseISO(s), "d MMM yy") : "—");
const STATUS: Record<string, string> = { searching: "reading the agreement…", proposed: "found - confirm it", confirmed: "confirmed", none_found: "no interest clause", failed: "search failed" };

export default function LateInterest() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin";
  const [err, setErr] = useState<string | null>(null);
  const [edit, setEdit] = useState<Record<string, { rate_pct?: string; compounding?: string; royalty_due_day?: string }>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const { data } = useQuery({
    queryKey: ["late_interest"],
    queryFn: async () => {
      const [terms, invs, fees] = await Promise.all([
        must(sb().from("late_payment_terms").select("*")),
        must(sb().from("fee_invoices").select("invoice_number,market_id,kind,description,currency,outstanding,due_date,contract_due_date,days_late,interest_accrued,interest_note,chase_action_id").gt("outstanding", 0).in("kind", ["royalty", "one_off", "header_only", "advance"]).order("due_date")),
        must(sb().from("fee_terms").select("market_id")),
      ]);
      return { terms: terms as Terms[], invs: invs as Inv[], feeMarkets: [...new Set((fees as { market_id: string }[]).map((f) => f.market_id))] };
    },
    refetchInterval: (q) => ((q.state.data as { terms: Terms[] } | undefined)?.terms.some((t) => t.status === "searching") ? 10000 : false),
  });
  if (!data) return <p className="text-sm text-gray-400">Loading…</p>;
  const name = (id: string) => markets.find((m) => m.id === id)?.name ?? "?";
  const late = data.invs.filter((i) => (i.days_late ?? 0) > 0);

  async function post(url: string, body: unknown, key: string) {
    setErr(null); setBusy(key);
    const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) setErr(j.error ?? `Error ${r.status}`);
    setBusy(null);
    invalidate("late_interest", "money_owed", "actions");
    return j;
  }

  return (
    <div className="space-y-4">
      {err && <p className="text-sm text-red-600">{err}</p>}
      <div>
        <div className="mb-1 flex items-center justify-between">
          <div className="text-xs font-semibold uppercase text-gray-500">Overdue invoices ({late.length})</div>
        </div>
        {!late.length ? <Empty>No partner invoice is past its due date.</Empty> : (
          <table className="w-full text-xs">
            <thead><tr className="text-left text-gray-500"><th className="py-1">Market</th><th>Invoice</th><th className="text-right">Unpaid</th><th>Due</th><th className="text-right">Days late</th><th className="text-right">Interest to date</th><th /></tr></thead>
            <tbody className="divide-y divide-gray-100">{late.map((i) => (
              <tr key={i.invoice_number} className="align-top">
                <td className="py-1.5">{name(i.market_id)}</td>
                <td>{i.invoice_number}<div className="max-w-[16rem] truncate text-[10px] text-gray-500" title={i.description ?? ""}>{i.description}</div></td>
                <td className="text-right tabular-nums">{money(i.currency, i.outstanding)}</td>
                <td className="whitespace-nowrap">{d(i.contract_due_date ?? i.due_date)}{i.contract_due_date && i.contract_due_date !== i.due_date && <div className="text-[10px] text-gray-500">Xero: {d(i.due_date)}</div>}</td>
                <td className={`text-right tabular-nums ${(i.days_late ?? 0) > 30 ? "font-semibold text-red-600" : "text-amber-700"}`}>{i.days_late}</td>
                <td className="text-right tabular-nums" title={i.interest_note ?? ""}>{i.interest_accrued != null ? money(i.currency, i.interest_accrued) : <span className="text-gray-400">not set</span>}</td>
                <td className="whitespace-nowrap pl-2 text-right">
                  {i.chase_action_id && <Link href={`?action=${i.chase_action_id}`} scroll={false} className="mr-2 text-brand-700 underline">chase task</Link>}
                  {admin && <button disabled={busy === i.invoice_number} onClick={() => post("/api/admin/late-terms/notice", { invoice_number: i.invoice_number }, i.invoice_number)}
                    className="btn-ghost py-0 text-[11px]">{busy === i.invoice_number ? "Drafting…" : i.chase_action_id ? "New draft" : "Draft chase email"}</button>}
                </td>
              </tr>
            ))}</tbody>
          </table>
        )}
        <p className="mt-1 text-[11px] text-gray-400">Royalty invoices are included. &ldquo;Due&rdquo; is the earlier of the agreement&rsquo;s date and Xero&rsquo;s. A chase email is saved as a draft on the chase task (open it in Outlook to review and send); nothing is sent by the Hub.</p>
      </div>

      <div>
        <div className="mb-1 flex items-center justify-between">
          <div className="text-xs font-semibold uppercase text-gray-500">Late-payment terms in the agreements</div>
          {admin && <button onClick={() => post("/api/admin/late-terms", { market: "all" }, "all")} className="btn-primary py-1 text-[11px]">Read every agreement (3–6 min)</button>}
        </div>
        <table className="w-full text-xs">
          <thead><tr className="text-left text-gray-500"><th className="py-1">Market</th><th>Status</th><th>Interest</th><th>Royalty due</th><th>Clause</th><th /></tr></thead>
          <tbody className="divide-y divide-gray-100">{data.feeMarkets.map((id) => {
            const t = data.terms.find((x) => x.market_id === id);
            const e = edit[id] ?? {};
            const code = markets.find((m) => m.id === id)?.code;
            return (
              <tr key={id} className="align-top">
                <td className="py-1.5 font-medium">{name(id)}</td>
                <td className={t?.status === "confirmed" ? "text-emerald-700" : t?.status === "proposed" ? "font-semibold text-amber-700" : t?.status === "failed" ? "text-red-600" : "text-gray-500"}>
                  {t ? STATUS[t.status] : "not read yet"}{t?.confirmed_by && t.status === "confirmed" && <div className="text-[10px] text-gray-500">by {t.confirmed_by}</div>}
                  {t?.error && <div className="text-[10px] text-red-600">{t.error.slice(0, 120)}</div>}</td>
                <td>{t && ["proposed", "confirmed"].includes(t.status) && admin ? (
                  <div className="flex flex-wrap items-center gap-1">
                    <input value={e.rate_pct ?? (t.rate_pct ?? "")} onChange={(x) => setEdit({ ...edit, [id]: { ...e, rate_pct: x.target.value } })} placeholder="%" className="input w-14 py-0 text-[11px]" />% a year,
                    <select value={e.compounding ?? (t.compounding ?? "simple")} onChange={(x) => setEdit({ ...edit, [id]: { ...e, compounding: x.target.value } })} className="input w-auto py-0 text-[11px]">
                      <option value="simple">simple</option><option value="monthly">compounded monthly</option><option value="daily">compounded daily</option>
                    </select>
                    {t.rate_basis && <div className="w-full text-[10px] text-gray-500">{t.rate_basis}</div>}
                  </div>) : t?.rate_pct ? `${t.rate_pct}% ${t.compounding ?? ""}` : t?.rate_basis ?? "—"}</td>
                <td>{t && ["proposed", "confirmed"].includes(t.status) && admin
                  ? <span>day <input value={e.royalty_due_day ?? (t.royalty_due_day ?? "")} onChange={(x) => setEdit({ ...edit, [id]: { ...e, royalty_due_day: x.target.value } })} className="input w-12 py-0 text-[11px]" /> of the next month</span>
                  : t?.royalty_due_day ? `day ${t.royalty_due_day} of the next month` : "—"}</td>
                <td className="max-w-sm">
                  {t?.clause_ref && <div>{t.clause_ref}{t.document_url && /^https?:/.test(t.document_url) && <> · <a href={t.document_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{t.document_title ?? "agreement"}</a></>}</div>}
                  {t?.quote && <details><summary className="cursor-pointer text-[10px] text-gray-500">wording</summary><blockquote className="border-l-2 border-gray-300 pl-2 text-[11px] italic text-gray-600">{t.quote}</blockquote></details>}
                  {t?.notes && <details><summary className="cursor-pointer text-[10px] font-semibold text-amber-700">notes to check before charging interest</summary><div className="text-[11px] text-amber-800">{t.notes}</div></details>}
                </td>
                <td className="whitespace-nowrap text-right">{admin && t?.status !== "searching" && <>
                  {t && ["proposed", "confirmed"].includes(t.status) && <button disabled={busy === id} onClick={() => post("/api/admin/late-terms/confirm", {
                    market_id: id, rate_pct: e.rate_pct ?? t.rate_pct, compounding: e.compounding ?? t.compounding ?? "simple", royalty_due_day: e.royalty_due_day ?? t.royalty_due_day }, id)}
                    className="btn-primary mr-1 py-0 text-[11px]">{t.status === "confirmed" ? "Save" : "Confirm"}</button>}
                  {t?.status === "proposed" && <button onClick={() => post("/api/admin/late-terms/confirm", { market_id: id, reject: true }, id)} className="btn-ghost mr-1 py-0 text-[11px]">No interest</button>}
                  <button onClick={() => post("/api/admin/late-terms", { market: code }, id)} className="btn-ghost py-0 text-[11px]">{t ? "Read again" : "Read agreement"}</button>
                </>}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
    </div>
  );
}
