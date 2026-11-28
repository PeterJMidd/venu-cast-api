"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";
import PrintButton from "@/components/PrintButton";
import FeeVerification from "@/components/FeeVerification";
import FeeSchedule from "@/components/FeeSchedule";
import WhtRegister from "@/components/WhtRegister";
import LateInterest from "@/components/LateInterest";

type Check = {
  id: string; market_id: string; period: string; fee_type: string; currency: string | null; partner_sales: number | null;
  invoiced_basis: number | null; rate_pct: number | null; expected: number | null; invoiced: number | null; paid: number | null;
  withheld: number | null; outstanding: number | null; invoice_numbers: string | null; status: string; notes: string | null; checked_at: string;
};
type OneOff = { invoice_number: string; market_id: string; invoice_date: string; due_date: string | null; status: string; currency: string;
  subtotal: number; paid: number; credited: number; outstanding: number; description: string | null; kind: string; account: string | null };

const STATUS: Record<string, { label: string; cls: string; icon: string }> = {
  ok: { label: "Reconciles", cls: "bg-emerald-50 text-emerald-800 border-emerald-200", icon: "✓" },
  check: { label: "Check", cls: "bg-amber-50 text-amber-800 border-amber-200", icon: "?" },
  variance: { label: "Doesn't reconcile", cls: "bg-red-50 text-red-700 border-red-200", icon: "≠" },
  missing: { label: "Not invoiced", cls: "bg-red-50 text-red-700 border-red-200", icon: "!" },
  overdue: { label: "Unpaid, overdue", cls: "bg-red-50 text-red-700 border-red-200", icon: "⏱" },
  pending: { label: "Month open", cls: "bg-gray-50 text-gray-500 border-gray-200", icon: "…" },
  info: { label: "Info", cls: "bg-gray-50 text-gray-500 border-gray-200", icon: "i" },
};
const n0 = (v: number | null | undefined) => (v == null ? "—" : Math.round(v).toLocaleString("en-AU"));

export default function FeesPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [sel, setSel] = useState<Check | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const { data: checks = [] } = useQuery({
    queryKey: ["fee_checks"],
    queryFn: async () => (await must(sb().from("fee_checks").select("*").order("period"))) as Check[],
  });
  const { data: allFeeInvoices = [] } = useQuery({
    queryKey: ["fee_invoices"],
    queryFn: async () => (await must(sb().from("fee_invoices").select("*").order("invoice_date", { ascending: false }))) as OneOff[],
  });
  const oneOffs = allFeeInvoices.filter((o) => o.kind !== "header_only");

  const { data: storeLines = [] } = useQuery({
    queryKey: ["royalty_lines", "all"],
    queryFn: async () => (await must(sb().from("royalty_lines").select("store_id,market_id,period,invoiced,basis,currency,invoice_number,stores(name,market_id)").order("period"))) as
      { store_id: string | null; market_id: string; period: string; invoiced: number; basis: number | null; currency: string; invoice_number: string; stores: { name: string; market_id: string } | null }[],
  });
  const storeRows = useMemo(() => {
    const m = new Map<string, { name: string; marketId: string; ccy: string; byPeriod: Record<string, { inv: number; basis: number | null }> }>();
    for (const l of storeLines) {
      const k = l.store_id ?? `?${l.market_id}`;
      const row = m.get(k) ?? { name: l.stores?.name ?? "Unmatched outlet", marketId: l.stores?.market_id ?? l.market_id, ccy: l.currency, byPeriod: {} };
      const cur = row.byPeriod[l.period] ?? { inv: 0, basis: 0 };
      row.byPeriod[l.period] = { inv: cur.inv + Number(l.invoiced), basis: (cur.basis ?? 0) + Number(l.basis ?? 0) };
      m.set(k, row);
    }
    return [...m.values()].sort((a, b) => a.marketId.localeCompare(b.marketId) || a.name.localeCompare(b.name));
  }, [storeLines]);
  const storePeriods = useMemo(() => [...new Set(storeLines.map((l) => l.period))].sort(), [storeLines]);

  const periods = useMemo(() => [...new Set(checks.map((c) => c.period))].sort(), [checks]);
  const rows = useMemo(() => markets.filter((m) => checks.some((c) => c.market_id === m.id)), [markets, checks]);
  const problems = checks.filter((c) => ["variance", "missing", "overdue"].includes(c.status));
  const owing = oneOffs.filter((o) => o.outstanding > 0);
  const lastRun = checks.reduce((a, c) => (c.checked_at > a ? c.checked_at : a), "");

  async function runNow() {
    setBusy(true);
    setMsg(null);
    const r = await fetch("/api/admin/fee-check", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    setMsg(r.ok ? `Checked ${j.stats.months} market-months: ${j.stats.ok} fine, ${j.stats.problems} problems.` : j.error ?? `Error ${r.status}`);
    invalidate("fee_checks", "fee_invoices", "issues");
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Fees &amp; royalties</h1>
          <p className="max-w-3xl text-sm text-gray-500">
            Every month, each partner&rsquo;s own sales (their Xero or Toast) × the agreement rate is compared with what Yochi IP invoiced in Xero,
            and whether it has been paid. Problems are raised in the Issues log automatically and clear themselves once fixed.
          </p>
        </div>
        <PrintButton />
        {me?.role === "admin" && (
          <div className="text-right">
            <button onClick={runNow} disabled={busy} className="btn-primary">{busy ? "Checking…" : "Run check now"}</button>
            <div className="mt-1 text-[11px] text-gray-500">{msg ?? (lastRun ? `Last checked ${new Date(lastRun).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}` : "Not run yet")}</div>
          </div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">Months checked</div><div className="mt-1 text-2xl font-bold">{checks.length}</div></div>
        <div className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">Reconcile</div><div className="mt-1 text-2xl font-bold text-emerald-700">{checks.filter((c) => c.status === "ok").length}</div></div>
        <div className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">Problems</div><div className={`mt-1 text-2xl font-bold ${problems.length ? "text-red-600" : ""}`}>{problems.length}</div></div>
        <div className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">One-off fees owing</div><div className={`mt-1 text-2xl font-bold ${owing.length ? "text-red-600" : ""}`}>{owing.length}</div></div>
      </div>

      <Section title="Royalties by month">
        {rows.length === 0 ? <Empty>No checks yet.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead><tr><th className="py-1 pr-3 text-left font-semibold text-gray-500">Market</th>
                {periods.map((p) => <th key={p} className="px-1 text-center font-normal text-gray-500">{format(parseISO(p), "MMM yy")}</th>)}</tr></thead>
              <tbody>{rows.map((m) => (
                <tr key={m.id} className="border-t border-gray-100">
                  <td className="whitespace-nowrap py-1.5 pr-3"><Link href={`/markets/${m.code}`} className="hover:underline">{m.name}</Link></td>
                  {periods.map((p) => {
                    const c = checks.find((x) => x.market_id === m.id && x.period === p);
                    if (!c) return <td key={p} className="px-1 text-center text-gray-300">·</td>;
                    const s = STATUS[c.status] ?? STATUS.info;
                    return (
                      <td key={p} className="px-1 py-1">
                        <button onClick={() => setSel(c)} title={s.label}
                          className={`w-full rounded border px-1.5 py-1 text-left ${s.cls} ${sel?.id === c.id ? "ring-2 ring-brand-500" : ""}`}>
                          <div className="font-semibold">{s.icon} {s.label}</div>
                          <div className="tabular-nums opacity-80">{c.currency} {n0(c.invoiced ?? c.expected)}</div>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
        {sel && (
          <div className="mt-4 rounded-lg border border-gray-200 p-3 text-sm">
            <div className="mb-2 flex items-center justify-between">
              <b>{markets.find((m) => m.id === sel.market_id)?.name} · {format(parseISO(sel.period), "MMMM yyyy")} royalty</b>
              <button onClick={() => setSel(null)} className="text-gray-400">✕</button>
            </div>
            <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs md:grid-cols-4">
              <div>Partner&rsquo;s sales (their books)</div><div className="tabular-nums">{sel.currency} {n0(sel.partner_sales)}</div>
              <div>Sales stated on invoices</div><div className="tabular-nums">{sel.currency} {n0(sel.invoiced_basis)}</div>
              <div>Agreement rate</div><div>{sel.rate_pct ?? "—"}%</div>
              <div>Expected royalty</div><div className="tabular-nums">{sel.currency} {n0(sel.expected)}</div>
              <div>Invoiced</div><div className="tabular-nums">{sel.currency} {n0(sel.invoiced)}</div>
              <div>Paid</div><div className="tabular-nums">{sel.currency} {n0(sel.paid)}</div>
              <div>Withheld / credited</div><div className="tabular-nums">{sel.currency} {n0(sel.withheld)}</div>
              <div>Outstanding</div><div className="tabular-nums">{sel.currency} {n0(sel.outstanding)}</div>
              <div>Invoices</div><div className="col-span-3">{sel.invoice_numbers ?? "—"}</div>
            </div>
            {sel.notes && <p className="mt-2 text-xs text-gray-700">{sel.notes}</p>}
          </div>
        )}
        <p className="mt-3 text-[11px] text-gray-400">
          Singapore and UK sales come from their own Xero; Texas from Toast. South East Asia, Florida and Hong Kong have no sales feed yet, so only the invoice maths and payment are checked.
          A 10% credit on Singapore invoices is the withholding tax; make sure each WHT certificate is on file.
        </p>
      </Section>

      <Section title="Overdue invoices and late-payment interest">
        <LateInterest />
      </Section>

      <Section title="Fee terms vs the signed agreements">
        <FeeVerification />
      </Section>

      <Section title="Up-front and milestone fees: agreement vs invoices">
        <FeeSchedule />
      </Section>

      <Section title="Withholding tax and certificates">
        <WhtRegister />
      </Section>

      <Section title="Royalties by store">
        {storeRows.length === 0 ? <Empty>No store-level royalties yet.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead><tr className="text-gray-500"><th className="py-1 text-left">Store</th><th className="text-left">Market</th>
                {storePeriods.map((p) => <th key={p} className="px-2 text-right font-normal">{format(parseISO(p), "MMM yy")}</th>)}<th className="px-2 text-right">Total</th></tr></thead>
              <tbody className="divide-y divide-gray-100">{storeRows.map((r) => {
                const tot = Object.values(r.byPeriod).reduce((a, x) => a + x.inv, 0);
                return (
                  <tr key={r.name + r.marketId}>
                    <td className="py-1.5 font-medium">{r.name}</td>
                    <td className="text-gray-500">{markets.find((m) => m.id === r.marketId)?.code}</td>
                    {storePeriods.map((p) => {
                      const c = r.byPeriod[p];
                      return <td key={p} className="px-2 text-right tabular-nums" title={c?.basis ? `Sales basis ${Math.round(c.basis).toLocaleString()}` : ""}>{c ? Math.round(c.inv).toLocaleString() : "·"}</td>;
                    })}
                    <td className="px-2 text-right font-semibold tabular-nums">{r.ccy} {Math.round(tot).toLocaleString()}</td>
                  </tr>
                );
              })}</tbody>
            </table>
          </div>
        )}
        <p className="mt-2 text-[11px] text-gray-400">Royalty invoiced per store per month (invoice currency). Hover a figure for the sales it was based on. Minimums are shown on each market&rsquo;s page.</p>
      </Section>

      <Section title="Fee invoices and credit notes (franchise income, income in advance)">
        {oneOffs.length === 0 ? <Empty>None in the period.</Empty> : (
          <table className="w-full text-xs">
            <thead><tr className="text-left text-gray-500"><th className="py-1">Invoice</th><th>Market</th><th>What</th><th>Date</th><th>Due</th><th className="text-right">Amount</th><th className="text-right">Paid</th><th className="text-right">Credited</th><th className="text-right">Outstanding</th><th>Status</th></tr></thead>
            <tbody className="divide-y divide-gray-100">{oneOffs.map((o) => {
              const late = o.outstanding > 0 && o.due_date && o.due_date < new Date().toISOString().slice(0, 10);
              return (
                <tr key={o.invoice_number}>
                  <td className="py-1.5">{o.invoice_number}</td>
                  <td>{markets.find((m) => m.id === o.market_id)?.code}</td>
                  <td className="max-w-xs truncate" title={`${o.account ?? ""}: ${o.description ?? ""}`}>{o.description}<div className="text-[10px] text-gray-400">{o.account}</div></td>
                  <td>{o.invoice_date}</td><td>{o.due_date ?? "—"}</td>
                  <td className="text-right tabular-nums">{o.currency} {n0(o.subtotal)}</td>
                  <td className="text-right tabular-nums">{n0(o.paid)}</td>
                  <td className="text-right tabular-nums">{n0(o.credited)}</td>
                  <td className={`text-right tabular-nums ${late ? "font-semibold text-red-600" : ""}`}>{n0(o.outstanding)}</td>
                  <td>{late ? <span className="text-red-600">⏱ Overdue</span> : o.kind === "credit" ? <span className="text-gray-500">Credit note</span> : o.status === "PAID" ? <span className="text-emerald-700">✓ Paid</span> : o.status}</td>
                </tr>
              );
            })}</tbody>
          </table>
        )}
      </Section>
    </div>
  );
}
