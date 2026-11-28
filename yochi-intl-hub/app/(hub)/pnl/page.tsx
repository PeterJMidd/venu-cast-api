"use client";

import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO, subMonths } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { renderMarkdown } from "@/lib/markdown";
import { Empty, Section } from "@/components/ui";
import PrintButton from "@/components/PrintButton";

type Pack = {
  id: string; market_id: string; period: string; currency: string; generated_at: string; commentary: string | null;
  data: { months: string[]; labels: string[]; partial: string | null;
    lines: { key: string; label: string; total: boolean; values: number[] }[];
    accounts: { account: string; line: string; values: number[] }[] };
};

const fmt = (v: number) => (v < 0 ? `(${Math.abs(v).toLocaleString("en-AU")})` : v.toLocaleString("en-AU"));
const pct = (v: number, base: number) => (base ? `${((v / base) * 100).toFixed(1)}%` : "—");

export default function PnlPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const withSource = useMemo(() => markets.filter((m) => m.sales_source), [markets]);
  const [code, setCode] = useState("");
  const [period, setPeriod] = useState(format(subMonths(new Date(), 1), "yyyy-MM"));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [drill, setDrill] = useState<string | null>(null);
  useEffect(() => { if (!code && withSource[0]) setCode(withSource[0].code); }, [withSource, code]);
  const market = markets.find((m) => m.code === code);

  const { data: pack, isLoading } = useQuery({
    queryKey: ["pnl_pack", market?.id, period],
    enabled: !!market,
    queryFn: async () => (await must(sb().from("pnl_packs").select("*").eq("market_id", market!.id).eq("period", `${period}-01`).maybeSingle())) as Pack | null,
  });

  async function build() {
    setBusy(true);
    setErr(null);
    const r = await fetch("/api/pnl", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ market: code, period }) });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    if (!r.ok) setErr(j.error ?? `Error ${r.status}`);
    invalidate("pnl_pack");
  }

  const months = Array.from({ length: 12 }, (_, i) => format(subMonths(new Date(), i + 1), "yyyy-MM"));
  const sales = pack?.data.lines.find((l) => l.key === "sales")?.values ?? [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">P&amp;L meetings</h1>
          <p className="text-sm text-gray-500">Each market&rsquo;s monthly P&amp;L from the partner&rsquo;s own books, with commentary, questions for the partner and an agenda. Built automatically on the 10th; rebuild any time.</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select value={code} onChange={(e) => setCode(e.target.value)} className="input w-auto">
            {withSource.map((m) => <option key={m.id} value={m.code}>{m.name}</option>)}
          </select>
          <select value={period} onChange={(e) => setPeriod(e.target.value)} className="input w-auto">
            {months.map((m) => <option key={m} value={m}>{format(parseISO(`${m}-01`), "MMMM yyyy")}</option>)}
          </select>
          {pack && <PrintButton />}
          {(me?.role === "admin" || me?.role === "member") && (
            <button onClick={build} disabled={busy || !code} className="btn-primary">{busy ? "Building… (about a minute)" : pack ? "Rebuild pack" : "Build pack"}</button>
          )}
        </div>
      </div>
      {err && <p className="text-sm text-red-600">{err}</p>}

      {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : !pack ? (
        <Empty>No pack for {market?.name ?? "this market"} in {format(parseISO(`${period}-01`), "MMMM yyyy")} yet. Press Build pack.</Empty>
      ) : (
        <>
          <Section title={`${market?.name} · ${format(parseISO(pack.period), "MMMM yyyy")} · ${pack.currency}`}
            action={<span className="text-[11px] text-gray-400">built {new Date(pack.generated_at).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })}</span>}>
            {pack.data.partial && <p className="mb-2 rounded bg-amber-50 px-2 py-1 text-xs text-amber-800">{pack.data.partial}</p>}
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-right text-[11px] uppercase text-gray-500">
                  <th className="py-1 text-left">Line</th>
                  {pack.data.labels.map((l, i) => <th key={l} className={i === 2 ? "text-gray-900" : ""}>{/LY/.test(l) ? `${format(parseISO(`${l.slice(0, 7)}-01`), "MMM yy")} LY` : format(parseISO(`${l}-01`), "MMM yy")}</th>)}
                  <th>% sales</th><th>vs prior</th><th>vs LY</th></tr></thead>
                <tbody>
                  {pack.data.lines.map((l) => {
                    const [, prev, cur, ly] = [l.values[0], l.values[1], l.values[2], l.values[3]];
                    const d = (a: number, b: number) => (b ? `${(((a - b) / Math.abs(b)) * 100).toFixed(0)}%` : "—");
                    const hasAccounts = pack.data.accounts.some((a) => a.line === l.key);
                    return (
                      <tr key={l.key} className={`${l.total ? "border-t border-gray-300 font-semibold" : ""} ${hasAccounts ? "cursor-pointer hover:bg-gray-50" : ""}`}
                        onClick={() => hasAccounts && setDrill(drill === l.key ? null : l.key)}>
                        <td className="py-1">{l.label}{hasAccounts && <span className="ml-1 text-[10px] text-gray-400">{drill === l.key ? "▾" : "▸"}</span>}</td>
                        {l.values.map((v, i) => <td key={i} className={`text-right tabular-nums ${i === 2 ? "text-gray-900" : "text-gray-500"}`}>{fmt(v)}</td>)}
                        <td className="text-right tabular-nums text-gray-500">{pct(cur, sales[2])}</td>
                        <td className="text-right tabular-nums text-gray-500">{d(cur, prev)}</td>
                        <td className="text-right tabular-nums text-gray-500">{d(cur, ly)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {drill && (
              <div className="mt-3 rounded-lg bg-gray-50 p-2">
                <div className="label">{pack.data.lines.find((l) => l.key === drill)?.label}: accounts</div>
                <table className="w-full text-xs">
                  <tbody>{pack.data.accounts.filter((a) => a.line === drill).map((a) => (
                    <tr key={a.account}><td className="py-0.5">{a.account}</td>{a.values.map((v, i) => <td key={i} className="text-right tabular-nums">{fmt(Math.round(v))}</td>)}</tr>
                  ))}</tbody>
                </table>
              </div>
            )}
            <p className="mt-2 text-[11px] text-gray-400">Costs shown as positive numbers. EBITDA excludes depreciation, interest and income tax. Figures at 100% of the partner entity (Yo-Chi&rsquo;s economic share: {market?.yochi_share ?? "n/a"}%).</p>
          </Section>
          <Section title="Commentary, questions and agenda">
            {pack.commentary ? <div className="prose-hub" dangerouslySetInnerHTML={{ __html: renderMarkdown(pack.commentary) }} />
              : <Empty>No commentary yet. Rebuild the pack to add it.</Empty>}
          </Section>
        </>
      )}
    </div>
  );
}
