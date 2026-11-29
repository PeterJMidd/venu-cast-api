"use client";

import { Fragment, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";
import PrintButton from "@/components/PrintButton";
import { selectAll } from "@/lib/pages";

type Sum = { org: number; account_code: string; market_id: string | null; label: string; costs: number; recovered: number; unrecovered: number;
  aged_60: number; oldest_open: string | null; last_recovery: string | null; overdue_invoices: number; overdue_amount: number; checked_at: string };
type Line = { id: number; org: number; account_code: string; txn_date: string; source: string; contact: string | null; description: string | null;
  invoice_number: string | null; amount: number; open_amount: number; age_days: number };
type Inv = { org: number; invoice_number: string; account_code: string; contact: string; invoice_date: string; due_date: string | null; currency: string;
  total: number; outstanding: number; status: string; description: string | null };

const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");
const ORG: Record<number, string> = { 14: "Embrace the Chi", 16: "Marroarchi" };

export default function RechargesPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [open, setOpen] = useState<string | null>(null);
  const [tab, setTab] = useState<"open" | "all" | "invoices">("open");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const { data: sums = [] } = useQuery({
    queryKey: ["recharge_summary"],
    queryFn: async () => (await must(sb().from("recharge_summary").select("*").order("unrecovered", { ascending: false }))) as Sum[],
  });
  const sel = sums.find((s) => `${s.org}:${s.account_code}` === open);
  const { data: lines = [] } = useQuery({
    queryKey: ["recharge_lines", open],
    enabled: !!sel,
    queryFn: async () => (await selectAll((a, b) => sb().from("recharge_lines").select("*").eq("org", sel!.org).eq("account_code", sel!.account_code).order("txn_date", { ascending: false }).order("id").range(a, b))) as Line[],
  });
  const { data: invs = [] } = useQuery({
    queryKey: ["recharge_invoices", open],
    enabled: !!sel,
    queryFn: async () => (await must(sb().from("recharge_invoices").select("*").eq("org", sel!.org).eq("account_code", sel!.account_code).order("invoice_date", { ascending: false }))) as Inv[],
  });

  const shown = sums.filter((s) => Math.abs(s.costs) + Math.abs(s.recovered) > 0);
  const tot = (k: keyof Sum) => shown.reduce((a, s) => a + Number(s[k]), 0);
  const name = (s: Sum) => (s.market_id ? markets.find((m) => m.id === s.market_id)?.name : "Yochi IP") ?? s.label;
  const lastRun = sums.reduce((a, s) => (s.checked_at > a ? s.checked_at : a), "");
  const today = new Date().toISOString().slice(0, 10);

  async function runNow() {
    setBusy(true); setMsg(null);
    const r = await fetch("/api/admin/recharges", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    setMsg(r.ok ? `Checked ${j.stats.accounts} accounts: AUD ${n0(j.stats.unrecovered)} not recharged, ${n0(j.stats.aged)} over 60 days.` : j.error ?? `Error ${r.status}`);
    invalidate("recharge_summary", "recharge_lines", "recharge_invoices", "issues");
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Recharges</h1>
          <p className="max-w-3xl text-sm text-gray-500">
            Costs Embrace the Chi and Marroarchi pay on a market&rsquo;s behalf go to that market&rsquo;s re-bill account; recharge invoices to the partner clear it.
            Whatever is left has not been recharged yet. Recharges clear the oldest costs first, so what stays open is the newest spend.
            Costs open more than 60 days, and recharge invoices unpaid past due, are raised in the Issues log.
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

      <div className="grid gap-3 md:grid-cols-4">
        {[["Costs paid for markets (FY27)", tot("costs"), ""], ["Recharged", tot("recovered"), ""], ["Not yet recharged", tot("unrecovered"), tot("unrecovered") > 0 ? "text-amber-700" : ""],
          ["Not recharged after 60 days", tot("aged_60"), tot("aged_60") > 0 ? "text-red-600" : ""]].map(([l, v, c]) => (
          <div key={l as string} className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">{l}</div><div className={`mt-1 text-2xl font-bold ${c}`}>AUD {n0(v as number)}</div></div>
        ))}
      </div>

      <Section title="By market">
        {shown.length === 0 ? <Empty>No recharge activity found yet. An admin can run the check.</Empty> : (
          <table className="w-full text-sm">
            <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Market</th><th>Account</th><th className="text-right">Costs</th><th className="text-right">Recharged</th>
              <th className="text-right">Not recharged</th><th className="text-right">Over 60 days</th><th>Oldest open</th><th>Last recharge</th><th>Unpaid invoices</th><th /></tr></thead>
            <tbody className="divide-y divide-gray-100">{shown.map((s) => {
              const k = `${s.org}:${s.account_code}`;
              return (
                <Fragment key={k}>
                  <tr className="align-top">
                    <td className="py-2 font-medium">{name(s)}</td>
                    <td className="text-xs text-gray-500">{ORG[s.org] ?? s.org} · {s.account_code}</td>
                    <td className="text-right tabular-nums">{n0(s.costs)}</td>
                    <td className="text-right tabular-nums">{n0(s.recovered)}</td>
                    <td className={`text-right font-semibold tabular-nums ${s.unrecovered > 1000 ? "text-amber-700" : ""}`}>{n0(s.unrecovered)}</td>
                    <td className={`text-right tabular-nums ${s.aged_60 > 0 ? "font-semibold text-red-600" : "text-gray-400"}`}>{n0(s.aged_60)}</td>
                    <td className="text-xs">{s.oldest_open ?? "—"}</td>
                    <td className="text-xs">{s.last_recovery ?? "never"}</td>
                    <td className="text-xs">{s.overdue_invoices ? <span className="text-red-600">⏱ {s.overdue_invoices} overdue ({n0(s.overdue_amount)})</span> : "—"}</td>
                    <td className="text-right"><button onClick={() => setOpen(open === k ? null : k)} className="text-xs text-brand-700 underline">{open === k ? "Hide" : "Detail"}</button></td>
                  </tr>
                  {open === k && (
                    <tr><td colSpan={10} className="bg-gray-50 p-3">
                      <div className="mb-2 flex gap-2 text-xs">
                        {([["open", "Costs not yet recharged"], ["all", "All entries"], ["invoices", "Recharge invoices"]] as const).map(([t, l]) => (
                          <button key={t} onClick={() => setTab(t)} className={tab === t ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>{l}</button>))}
                      </div>
                      {tab !== "invoices" ? (
                        <table className="w-full text-xs">
                          <thead><tr className="text-left text-gray-500"><th className="py-1">Date</th><th>Type</th><th>Supplier / partner</th><th>What</th><th>Ref</th><th className="text-right">Amount</th>{tab === "open" && <><th className="text-right">Still open</th><th className="text-right">Days</th></>}</tr></thead>
                          <tbody className="divide-y divide-gray-200">{lines.filter((l) => (tab === "open" ? l.open_amount > 0.005 : true)).map((l) => (
                            <tr key={l.id} className={tab === "open" && l.age_days > 60 ? "text-red-700" : ""}>
                              <td className="whitespace-nowrap py-1">{l.txn_date}</td><td className="whitespace-nowrap">{l.source}</td><td>{l.contact ?? "—"}</td>
                              <td className="max-w-md truncate" title={l.description ?? ""}>{l.description}</td><td>{l.invoice_number}</td>
                              <td className="text-right tabular-nums">{n0(l.amount)}</td>
                              {tab === "open" && <><td className="text-right font-semibold tabular-nums">{n0(l.open_amount)}</td><td className="text-right">{l.age_days}</td></>}
                            </tr>))}</tbody>
                        </table>
                      ) : invs.length === 0 ? <Empty>No recharge invoices raised from this account.</Empty> : (
                        <table className="w-full text-xs">
                          <thead><tr className="text-left text-gray-500"><th className="py-1">Invoice</th><th>To</th><th>What</th><th>Date</th><th>Due</th><th className="text-right">Total</th><th className="text-right">Unpaid</th><th>Status</th></tr></thead>
                          <tbody className="divide-y divide-gray-200">{invs.map((i) => {
                            const late = i.outstanding > 0 && i.due_date && i.due_date < today && i.status === "AUTHORISED";
                            return (
                              <tr key={i.invoice_number}>
                                <td className="py-1">{i.invoice_number}</td><td>{i.contact}</td><td className="max-w-xs truncate" title={i.description ?? ""}>{i.description}</td>
                                <td>{i.invoice_date}</td><td>{i.due_date ?? "—"}</td>
                                <td className="text-right tabular-nums">{i.currency} {n0(i.total)}</td>
                                <td className={`text-right tabular-nums ${late ? "font-semibold text-red-600" : ""}`}>{n0(i.outstanding)}</td>
                                <td>{late ? <span className="text-red-600">⏱ Overdue</span> : i.status === "PAID" ? <span className="text-emerald-700">✓ Paid</span> : i.status}</td>
                              </tr>);
                          })}</tbody>
                        </table>
                      )}
                    </td></tr>
                  )}
                </Fragment>
              );
            })}</tbody>
            <tfoot><tr className="border-t-2 border-gray-300 font-semibold"><td className="py-2">Total</td><td /><td className="text-right tabular-nums">{n0(tot("costs"))}</td><td className="text-right tabular-nums">{n0(tot("recovered"))}</td>
              <td className="text-right tabular-nums">{n0(tot("unrecovered"))}</td><td className="text-right tabular-nums">{n0(tot("aged_60"))}</td><td colSpan={4} /></tr></tfoot>
          </table>
        )}
        <p className="mt-2 text-[11px] text-gray-400">AUD, ex GST, from the FY27 Xero files (from 1 Jul 2026). Manual journals that move costs between markets show as costs or recharges on each side. The Yochi IP line holds costs to be recharged to Yochi IP (e.g. New York set-up) and is visible to admins only.</p>
      </Section>
    </div>
  );
}
