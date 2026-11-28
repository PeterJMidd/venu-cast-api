"use client";

// Money to collect, per market: unpaid fee invoices, agreement fees with no or
// partial invoice, and costs paid on the market's behalf not yet recharged.
// Fee amounts stay in their invoice currency (no FX); recharges are AUD.
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useMarkets } from "@/lib/hooks";
import { Empty } from "./ui";

type FeeInv = { invoice_number: string; market_id: string; currency: string | null; outstanding: number; due_date: string | null; kind: string };
type Sched = { market_id: string; amount: number; billed: number; currency: string | null; status: string; state: string | null; pattern: string; label: string };
type Rc = { market_id: string | null; unrecovered: number; aged_60: number; overdue_invoices: number; overdue_amount: number };

const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");
const C = { open: "#fab219", aged: "#d03b3b", grid: "#e1e0d9" };

export default function MoneyOwed({ marketId }: { marketId?: string }) {
  const { data: markets = [] } = useMarkets();
  const { data, isLoading } = useQuery({
    queryKey: ["money_owed"],
    queryFn: async () => {
      const s = sb();
      const [inv, sched, rc] = await Promise.all([
        must(s.from("fee_invoices").select("invoice_number,market_id,currency,outstanding,due_date,kind").gt("outstanding", 0)),
        must(s.from("fee_schedule").select("market_id,amount,billed,currency,status,state,pattern,label").eq("is_current", true).in("status", ["not_found", "part"]).eq("pattern", "one_off")),
        must(s.from("recharge_summary").select("market_id,unrecovered,aged_60,overdue_invoices,overdue_amount")),
      ]);
      return { inv: inv as FeeInv[], sched: (sched as Sched[]).filter((x) => !x.state), rc: rc as Rc[] };
    },
  });
  if (isLoading || !data) return <p className="text-sm text-gray-400">Loading…</p>;
  const today = new Date().toISOString().slice(0, 10);
  const scope = (id: string | null) => !marketId || id === marketId || markets.find((m) => m.id === id)?.parent_id === marketId;
  const ids = [...new Set([...data.inv.map((x) => x.market_id), ...data.sched.map((x) => x.market_id), ...data.rc.filter((r) => r.unrecovered > 1 || r.overdue_invoices).map((r) => r.market_id)])]
    .filter((id): id is string => !!id && scope(id));
  const yochiIp = !marketId ? data.rc.filter((r) => !r.market_id).reduce((a, r) => a + Number(r.unrecovered), 0) : 0;
  if (!ids.length && !yochiIp) return <Empty>Nothing owed: fees paid, agreement fees billed and costs recharged.</Empty>;

  const rows = ids.map((id) => {
    const m = markets.find((x) => x.id === id);
    const inv = data.inv.filter((x) => x.market_id === id);
    const byCcy = new Map<string, { amt: number; late: number }>();
    for (const i of inv) {
      const k = i.currency ?? "";
      const cur = byCcy.get(k) ?? { amt: 0, late: 0 };
      cur.amt += Number(i.outstanding);
      if (i.due_date && i.due_date < today) cur.late += Number(i.outstanding);
      byCcy.set(k, cur);
    }
    const rc = data.rc.filter((r) => r.market_id === id);
    return { id, name: m?.name ?? "?", code: m?.code ?? "", byCcy, sched: data.sched.filter((x) => x.market_id === id),
      unrec: rc.reduce((a, r) => a + Number(r.unrecovered), 0), aged: rc.reduce((a, r) => a + Number(r.aged_60), 0),
      odN: rc.reduce((a, r) => a + r.overdue_invoices, 0), odAmt: rc.reduce((a, r) => a + Number(r.overdue_amount), 0) };
  }).sort((a, b) => b.unrec - a.unrec);
  const maxRc = Math.max(1, ...rows.map((r) => r.unrec));

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead><tr className="text-left text-[11px] uppercase text-gray-500">
          {!marketId && <th className="py-1">Market</th>}<th>Fee invoices unpaid</th><th>Agreement fees not billed</th><th className="w-1/3">Costs not recharged (AUD)</th><th>Recharge invoices overdue</th></tr></thead>
        <tbody className="divide-y divide-gray-100">{rows.map((r) => (
          <tr key={r.id} className="align-top">
            {!marketId && <td className="py-2 font-medium"><Link href={`/markets/${r.code}`} className="hover:underline">{r.name}</Link></td>}
            <td className="py-2">{[...r.byCcy.entries()].map(([c, v]) => (
              <div key={c} className="tabular-nums">{c} {n0(v.amt)}{v.late > 0 && <span className="ml-1 font-semibold text-red-600">({n0(v.late)} overdue)</span>}</div>))}
              {!r.byCcy.size && <span className="text-gray-400">—</span>}</td>
            <td className="py-2">{r.sched.map((s, i) => (
              <div key={i} className="max-w-[16rem] truncate" title={s.label}>{s.currency} {n0(s.amount - Number(s.billed))} · <span className="text-gray-500">{s.label}</span></div>))}
              {!r.sched.length && <span className="text-gray-400">—</span>}</td>
            <td className="py-2">
              {r.unrec > 1 ? (
                <div className="flex items-center gap-2" title={`AUD ${n0(r.unrec)} not recharged, of which ${n0(r.aged)} over 60 days`}>
                  <div className="flex h-3 flex-1 gap-[2px]">
                    <div style={{ width: `${(Math.max(0, r.unrec - r.aged) / maxRc) * 100}%`, background: C.open, borderRadius: r.aged ? "4px 0 0 4px" : 4 }} />
                    {r.aged > 0 && <div style={{ width: `${(r.aged / maxRc) * 100}%`, background: C.aged, borderRadius: r.unrec - r.aged > 0 ? "0 4px 4px 0" : 4 }} />}
                  </div>
                  <span className="w-16 text-right tabular-nums">{n0(r.unrec)}</span>
                </div>
              ) : <span className="text-gray-400">—</span>}
            </td>
            <td className="py-2">{r.odN ? <span className="text-red-600">{r.odN} · {n0(r.odAmt)}</span> : <span className="text-gray-400">—</span>}</td>
          </tr>
        ))}</tbody>
      </table>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[#52514e]">
        <span className="flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: C.open }} />Not recharged</span>
        <span className="flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: C.aged }} />Not recharged after 60 days</span>
        {yochiIp > 1 && <span>· Yochi IP costs not recharged: AUD {n0(yochiIp)}</span>}
        <span className="ml-auto"><Link href="/fees" className="text-brand-700 underline">Fees</Link> · <Link href="/recharges" className="text-brand-700 underline">Recharges</Link></span>
      </div>
    </div>
  );
}
