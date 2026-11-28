"use client";

// Up-front and milestone fees from the agreements, matched to Yochi IP's invoices.
import { Fragment, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty } from "./ui";

type Row = { id: string; market_id: string; fee_type: string; label: string; amount: number; currency: string | null; due_rule: string | null; clause: string | null;
  pattern: "one_off" | "per_store" | "conditional" | "total"; source: string; document_url: string | null; matched: string[]; linked: string[];
  billed: number; paid: number; outstanding: number; status: string; state: string | null; note: string | null; decided_by: string | null };
type Inv = { invoice_number: string; market_id: string; invoice_date: string; currency: string | null; subtotal: number; outstanding: number; status: string; kind: string; description: string | null };

const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");
const PATTERN: Record<string, string> = { one_off: "Once", per_store: "Per store", conditional: "If triggered", total: "Total of the fees below" };
const STATE: Record<string, string> = { not_due: "Not due yet", waived: "Waived", n_a: "Not applicable" };

function badge(r: Row) {
  if (r.state) return <span className="rounded bg-gray-100 px-1.5 py-0.5 text-gray-600">{STATE[r.state]}</span>;
  if (r.status === "billed") return r.outstanding > 0
    ? <span className="rounded bg-amber-50 px-1.5 py-0.5 text-amber-800">Billed, {n0(r.outstanding)} unpaid</span>
    : <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-emerald-700">✓ Billed and paid</span>;
  if (r.status === "part") return <span className="rounded bg-amber-50 px-1.5 py-0.5 font-semibold text-amber-800">Part billed ({n0(r.billed)} of {n0(r.amount)})</span>;
  if (r.status === "not_found") return <span className="rounded bg-red-50 px-1.5 py-0.5 font-semibold text-red-700">No invoice found</span>;
  return <span className="text-gray-400">{r.pattern === "total" ? "—" : "None billed yet"}</span>;
}

export default function FeeSchedule() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const admin = me?.role === "admin";
  const [open, setOpen] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { data: rows = [] } = useQuery({
    queryKey: ["fee_schedule"],
    queryFn: async () => (await must(sb().from("fee_schedule").select("*").eq("is_current", true).order("amount", { ascending: false }))) as Row[],
  });
  const { data: invoices = [] } = useQuery({
    queryKey: ["fee_invoices"],
    queryFn: async () => (await must(sb().from("fee_invoices").select("*").order("invoice_date", { ascending: false }))) as Inv[],
  });
  const firstDate = invoices.reduce((a, i) => (!a || i.invoice_date < a ? i.invoice_date : a), "");

  async function save(r: Row, change: { linked?: string[]; state?: string | null; note?: string | null }) {
    setErr(null);
    const res = await fetch("/api/admin/fee-schedule", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ id: r.id, ...change }) });
    if (!res.ok) setErr((await res.json().catch(() => ({}))).error ?? `Error ${res.status}`);
    invalidate("fee_schedule", "issues");
  }

  if (!rows.length) return <Empty>No agreement fees yet. Check an agreement above to build the register.</Empty>;
  const byMarket = markets.filter((m) => rows.some((r) => r.market_id === m.id));
  const toChase = rows.filter((r) => !r.state && (r.status === "not_found" || r.status === "part") && r.pattern === "one_off");
  return (
    <div>
      {err && <p className="mb-2 text-sm text-red-600">{err}</p>}
      <p className="mb-3 text-xs text-gray-600">
        {toChase.length ? <><b className="text-red-700">{toChase.length}</b> one-off fee{toChase.length > 1 ? "s" : ""} with no or partial invoice: </> : "Every one-off fee has been billed or marked. "}
        {toChase.slice(0, 6).map((r) => `${markets.find((m) => m.id === r.market_id)?.code} ${r.currency ?? ""} ${n0(r.amount)}`).join(", ")}
      </p>
      <table className="w-full text-xs">
        <thead><tr className="text-left text-gray-500"><th className="py-1">Fee</th><th className="text-right">Amount</th><th>When</th><th>Payable</th><th>Invoices</th><th>Status</th><th /></tr></thead>
        <tbody>{byMarket.map((m) => (
          <Fragment key={m.id}>
            <tr><td colSpan={7} className="pt-3 text-sm font-semibold">{m.name}
              {rows.find((r) => r.market_id === m.id)?.source === "hub" && <span className="ml-2 text-[10px] font-normal text-amber-700">from Hub fee terms (agreement not read yet)</span>}</td></tr>
            {rows.filter((r) => r.market_id === m.id).sort((a, b) => (a.pattern === "total" ? -1 : 0) - (b.pattern === "total" ? -1 : 0)).map((r) => {
              const all = [...new Set([...r.matched, ...r.linked])];
              const candidates = invoices.filter((i) => i.market_id === m.id && i.kind !== "credit" && !all.includes(i.invoice_number));
              const credits = invoices.filter((i) => i.market_id === m.id && i.kind === "credit");
              return (
                <Fragment key={r.id}>
                  <tr className={`border-t border-gray-100 align-top ${r.pattern === "total" ? "text-gray-500" : ""}`}>
                    <td className="max-w-xs py-1.5">{r.label}{r.clause && <div className="text-[10px] text-gray-500">{r.clause}</div>}</td>
                    <td className="whitespace-nowrap text-right tabular-nums">{r.currency} {n0(r.amount)}</td>
                    <td className="whitespace-nowrap">{PATTERN[r.pattern]}</td>
                    <td className="max-w-[14rem] text-gray-600" title={r.due_rule ?? ""}>{(r.due_rule ?? "—").slice(0, 90)}{(r.due_rule ?? "").length > 90 ? "…" : ""}</td>
                    <td>{all.map((n) => {
                      const i = invoices.find((x) => x.invoice_number === n);
                      return <div key={n} className="whitespace-nowrap">{n}{i ? ` · ${i.currency} ${n0(i.subtotal)}${i.outstanding > 0 ? ` (${n0(i.outstanding)} due)` : ""}` : ""}{r.linked.includes(n) ? " ✎" : ""}</div>;
                    })}</td>
                    <td className="whitespace-nowrap">{badge(r)}{r.note && <div className="mt-0.5 max-w-[12rem] whitespace-normal text-[10px] text-gray-500">{r.note}</div>}</td>
                    <td className="whitespace-nowrap text-right">{admin && r.pattern !== "total" && <button onClick={() => setOpen(open === r.id ? null : r.id)} className="text-brand-700 underline">{open === r.id ? "Close" : "Edit"}</button>}</td>
                  </tr>
                  {open === r.id && (
                    <tr><td colSpan={7} className="bg-gray-50 p-3">
                      <div className="grid gap-3 md:grid-cols-2">
                        <div>
                          <div className="label">Link an invoice</div>
                          {candidates.length === 0 ? <p className="text-gray-400">No other invoices for this market.</p> : (
                            <ul className="max-h-48 overflow-auto">{candidates.map((i) => (
                              <li key={i.invoice_number} className="flex items-center gap-2 py-0.5">
                                <button onClick={() => save(r, { linked: [...r.linked, i.invoice_number] })} className="btn-ghost py-0 text-[11px]">Link</button>
                                <span>{i.invoice_number} · {i.invoice_date} · {i.currency} {n0(i.subtotal)} · <span className="text-gray-500">{(i.description ?? i.kind).slice(0, 70)}</span></span>
                              </li>))}</ul>
                          )}
                          {r.linked.length > 0 && <button onClick={() => save(r, { linked: [] })} className="mt-1 text-[11px] text-red-600 underline">Remove linked invoices</button>}
                          {credits.length > 0 && <div className="mt-2 text-[11px] text-gray-500">Credit notes: {credits.map((c) => `${c.invoice_number} ${n0(c.subtotal)} (${(c.description ?? "").slice(0, 80)})`).join("; ")}</div>}
                        </div>
                        <div>
                          <div className="label">Or mark it</div>
                          <div className="flex flex-wrap gap-1">
                            {Object.entries(STATE).map(([k, v]) => (
                              <button key={k} onClick={() => save(r, { state: r.state === k ? null : k })} className={r.state === k ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>{v}</button>))}
                          </div>
                          <textarea defaultValue={r.note ?? ""} onBlur={(e) => e.target.value !== (r.note ?? "") && save(r, { note: e.target.value })}
                            placeholder="Note (e.g. trigger not reached, billed by the JV, offset against the deposit)" className="input mt-2 h-16 w-full text-xs" />
                          {r.decided_by && <div className="text-[10px] text-gray-400">Last changed by {r.decided_by}</div>}
                        </div>
                      </div>
                    </td></tr>
                  )}
                </Fragment>
              );
            })}
          </Fragment>
        ))}</tbody>
      </table>
      <p className="mt-2 text-[11px] text-gray-400">
        Fees come from the latest agreement check above. Invoices are matched automatically by amount and currency (or a shared country name); link others by hand.
        Xero line detail in the lake starts 1 Jul 2026; older invoices{firstDate ? ` (from ${firstDate})` : ""} are matched on amount only. A fee due on signing with no invoice is raised in the Issues log.
      </p>
    </div>
  );
}
