"use client";

// One-page compliance status per market, for the board and Janine. Printable
// ("Save as PDF"). Every figure comes from the Hub's registers and checks; the
// status for each market is stated with its reason, not shown by colour alone.
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useMarkets, useMe } from "@/lib/hooks";
import { useDecisions } from "@/lib/decisions";
import PrintButton from "@/components/PrintButton";
import { Empty } from "@/components/ui";

type Ev = { market_id: string | null; title: string; starts_on: string; status: string; document_id: string | null; filed_on: string | null };
type Ob = { market_id: string | null; needs_verification: boolean };
type Iss = { market_id: string | null; title: string; severity: string };
type Inv = { market_id: string; invoice_number: string; currency: string | null; outstanding: number; days_late: number | null; interest_accrued: number | null };
type Wht = { market_id: string | null; certificate_status: string; amount_aud: number };
type Rc = { market_id: string | null; unrecovered: number; aged_60: number };

const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");
const dd = (s: string) => format(parseISO(s), "d MMM");

export default function BoardPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const { data: decisions = [] } = useDecisions(me?.role === "admin");
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const in90 = new Date(Date.now() + 90 * 86400_000).toISOString().slice(0, 10);
  const yearAgo = new Date(Date.now() - 365 * 86400_000).toISOString().slice(0, 10);
  const { data, isLoading } = useQuery({
    queryKey: ["board_report", today],
    queryFn: async () => {
      const s = sb();
      const [ev, ob, iss, inv, wht, rc] = await Promise.all([
        must(s.from("events").select("market_id,title,starts_on,status,document_id,filed_on").eq("kind", "deadline").gte("starts_on", yearAgo).lte("starts_on", in90).order("starts_on")),
        must(s.from("obligations").select("market_id,needs_verification").eq("is_active", true)),
        must(s.from("issues").select("market_id,title,severity").neq("status", "resolved").in("severity", ["critical", "high"])),
        must(s.from("fee_invoices").select("market_id,invoice_number,currency,outstanding,days_late,interest_accrued").gt("outstanding", 0).gt("days_late", 0)),
        must(s.from("wht_items").select("market_id,certificate_status,amount_aud")),
        must(s.from("recharge_summary").select("market_id,unrecovered,aged_60")),
      ]);
      return { ev: ev as Ev[], ob: ob as Ob[], iss: iss as Iss[], inv: inv as Inv[], wht: wht as Wht[], rc: rc as Rc[] };
    },
  });
  if (isLoading || !data) return <p className="text-sm text-gray-400">Loading…</p>;

  // markets that have anything to report, plus group-wide (Australia)
  const keys = [...new Set([...data.ob.map((o) => o.market_id), ...data.ev.map((e) => e.market_id), ...data.inv.map((i) => i.market_id), ...data.iss.map((i) => i.market_id)])];
  const rows = keys.map((id) => {
    const m = markets.find((x) => x.id === id);
    const ev = data.ev.filter((e) => e.market_id === id);
    const overdue = ev.filter((e) => e.starts_on < today && ["open", "in_progress"].includes(e.status));
    const next = ev.filter((e) => e.starts_on >= today && ["open", "in_progress"].includes(e.status));
    const filed = ev.filter((e) => e.status === "filed");
    const obs = data.ob.filter((o) => o.market_id === id);
    const iss = data.iss.filter((i) => i.market_id === id);
    const crit = decisions.filter((d) => d.type === "urgent" && d.rank === 0 && d.market_id === id);
    const inv = data.inv.filter((i) => i.market_id === id);
    const money = new Map<string, { amt: number; int: number; days: number }>();
    for (const i of inv) {
      const k = i.currency ?? "";
      const c = money.get(k) ?? { amt: 0, int: 0, days: 0 };
      c.amt += Number(i.outstanding); c.int += Number(i.interest_accrued ?? 0); c.days = Math.max(c.days, i.days_late ?? 0);
      money.set(k, c);
    }
    const whtMissing = data.wht.filter((w) => w.market_id === id && w.certificate_status !== "received");
    const rc = data.rc.filter((r) => r.market_id === id).reduce((a, r) => ({ un: a.un + Number(r.unrecovered), aged: a.aged + Number(r.aged_60) }), { un: 0, aged: 0 });
    const reasons: string[] = [];
    if (overdue.length) reasons.push(`${overdue.length} filing${overdue.length === 1 ? "" : "s"} overdue`);
    if (crit.length) reasons.push(`${crit.length} critical problem${crit.length === 1 ? "" : "s"}`);
    if (iss.some((i) => i.severity === "critical")) reasons.push("critical issue open");
    const oldMoney = [...money.values()].some((v) => v.days > 30);
    if (oldMoney) reasons.push("money overdue 30+ days");
    const amber: string[] = [];
    if (iss.length && !iss.some((i) => i.severity === "critical")) amber.push(`${iss.length} high issue${iss.length === 1 ? "" : "s"}`);
    if (money.size && !oldMoney) amber.push("money overdue");
    if (obs.some((o) => o.needs_verification)) amber.push(`${obs.filter((o) => o.needs_verification).length} dates not verified`);
    if (whtMissing.length) amber.push(`${whtMissing.length} WHT certificate${whtMissing.length === 1 ? "" : "s"} missing`);
    if (rc.aged >= 5000) amber.push(`AUD ${n0(rc.aged)} not recharged after 60 days`);
    const status = reasons.length ? "Action needed" : amber.length ? "Watch" : "On track";
    return { id, name: m?.name ?? "Group-wide (Australia)", code: m?.code ?? "", stage: m?.stage ?? "", sort: m?.sort ?? 0, status, why: reasons.length ? reasons : amber,
      overdue, next, filed, filedWithCopy: filed.filter((e) => e.document_id).length, obs, iss, crit, money, whtMissing, rc };
  }).sort((a, b) => ["Action needed", "Watch", "On track"].indexOf(a.status) - ["Action needed", "Watch", "On track"].indexOf(b.status) || a.sort - b.sort);

  const tot = {
    overdue: rows.reduce((a, r) => a + r.overdue.length, 0), next: rows.reduce((a, r) => a + r.next.length, 0),
    verified: data.ob.filter((o) => !o.needs_verification).length, obs: data.ob.length,
    filed: rows.reduce((a, r) => a + r.filed.length, 0), copies: rows.reduce((a, r) => a + r.filedWithCopy, 0),
    crit: decisions.filter((d) => d.type === "urgent" && d.rank === 0).length, action: rows.filter((r) => r.status === "Action needed").length,
  };
  const CLS: Record<string, string> = { "Action needed": "bg-red-50 text-red-800 border-red-200", Watch: "bg-amber-50 text-amber-900 border-amber-200", "On track": "bg-emerald-50 text-emerald-800 border-emerald-200" };

  if (!rows.length) return <Empty>Nothing to report yet.</Empty>;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">International compliance status</h1>
          <p className="text-sm text-gray-500">As at {format(parseISO(today), "d MMMM yyyy")} · from the Hub&rsquo;s registers and checks · prepared for the board</p>
        </div>
        <PrintButton label="Print / save as PDF" />
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {[
          ["Markets needing action", `${tot.action} of ${rows.length}`, tot.action ? "text-red-700" : ""],
          ["Filings overdue", String(tot.overdue), tot.overdue ? "text-red-700" : ""],
          ["Filings due in 90 days", String(tot.next), ""],
          ["Critical problems", me?.role === "admin" ? String(tot.crit) : "—", tot.crit ? "text-red-700" : ""],
          ["Deadlines verified", `${tot.verified} of ${tot.obs}`, tot.verified < tot.obs ? "text-amber-700" : ""],
          ["Filed with a copy (12 mths)", `${tot.copies} of ${tot.filed}`, tot.copies < tot.filed ? "text-amber-700" : ""],
        ].map(([l, v, c]) => (
          <div key={l} className="card p-3"><div className="text-[11px] font-semibold uppercase text-gray-500">{l}</div><div className={`text-xl font-bold ${c}`}>{v}</div></div>
        ))}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Market</th><th>Status</th><th>Why</th><th className="text-right">Overdue</th><th className="text-right">Next 90 days</th><th>Money overdue</th></tr></thead>
          <tbody className="divide-y divide-gray-100">{rows.map((r) => (
            <tr key={r.id ?? "GRP"} className="align-top">
              <td className="py-2 font-medium">{r.code ? <Link href={`/markets/${r.code}`} className="hover:underline">{r.name}</Link> : r.name}</td>
              <td><span className={`whitespace-nowrap rounded border px-1.5 py-0.5 text-[11px] font-semibold ${CLS[r.status]}`}>{r.status}</span></td>
              <td className="text-xs text-gray-700">{r.why.join("; ") || "—"}</td>
              <td className={`text-right tabular-nums ${r.overdue.length ? "font-semibold text-red-700" : ""}`}>{r.overdue.length}</td>
              <td className="text-right tabular-nums">{r.next.length}</td>
              <td className="text-xs">{[...r.money.entries()].map(([c, v]) => <div key={c} className="tabular-nums">{c} {n0(v.amt)}{v.int > 0 && ` + ${n0(v.int)} interest`} <span className="text-gray-500">({v.days}d)</span></div>)}{!r.money.size && "—"}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        {rows.filter((r) => r.status !== "On track").map((r) => (
          <div key={r.id ?? "GRP"} className="card break-inside-avoid p-3 text-xs">
            <div className="mb-1 flex items-center justify-between"><b className="text-sm">{r.name}</b><span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${CLS[r.status]}`}>{r.status}</span></div>
            {r.crit.length > 0 && <><div className="mt-1 font-semibold text-red-800">Critical problems</div><ul className="list-disc pl-4">{r.crit.slice(0, 5).map((c) => <li key={c.key}>{c.title}{c.due ? ` (act by ${dd(c.due)})` : ""}</li>)}</ul></>}
            {r.overdue.length > 0 && <><div className="mt-1 font-semibold">Overdue filings</div><ul className="list-disc pl-4">{r.overdue.slice(0, 5).map((e, i) => <li key={i}>{e.title} (due {dd(e.starts_on)})</li>)}{r.overdue.length > 5 && <li>…and {r.overdue.length - 5} more</li>}</ul></>}
            {r.iss.length > 0 && <><div className="mt-1 font-semibold">Open high and critical issues</div><ul className="list-disc pl-4">{r.iss.slice(0, 4).map((i, k) => <li key={k}>{i.title}</li>)}{r.iss.length > 4 && <li>…and {r.iss.length - 4} more</li>}</ul></>}
            {r.next.length > 0 && <><div className="mt-1 font-semibold">Next due</div><ul className="list-disc pl-4">{r.next.slice(0, 3).map((e, i) => <li key={i}>{dd(e.starts_on)}: {e.title}</li>)}</ul></>}
            <div className="mt-1 text-gray-500">{r.obs.length ? `${r.obs.filter((o) => !o.needs_verification).length} of ${r.obs.length} deadlines verified` : ""}{r.whtMissing.length ? ` · ${r.whtMissing.length} WHT certificates missing (AUD ${n0(r.whtMissing.reduce((a, w) => a + Number(w.amount_aud), 0))})` : ""}{r.rc.un > 1 ? ` · AUD ${n0(r.rc.un)} not recharged` : ""}</div>
          </div>
        ))}
      </div>
      <p className="text-[11px] text-gray-400">Status: <b>Action needed</b> = an overdue filing, a critical problem or issue, or money overdue more than 30 days; <b>Watch</b> = high issues, recent overdue money, unverified deadlines, missing WHT certificates or costs not recharged after 60 days. Deadlines are &ldquo;verified&rdquo; once checked against the authority&rsquo;s rules and accepted in Decisions.</p>
    </div>
  );
}
