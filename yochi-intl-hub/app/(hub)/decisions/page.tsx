"use client";

// One queue for every decision the Hub's checks are waiting on, most urgent first.
import Link from "next/link";
import { useState } from "react";
import { format, parseISO } from "date-fns";
import { useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { useDecisions, type Decision } from "@/lib/decisions";
import { Empty } from "@/components/ui";

export default function DecisionsPage() {
  const { data: me } = useMe();
  const admin = me?.role === "admin";
  const { data: items = [], isLoading } = useDecisions(admin);
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [group, setGroup] = useState("");
  const [market, setMarket] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [done, setDone] = useState<Record<string, string>>({});
  const [err, setErr] = useState<string | null>(null);
  if (me && !admin) return <Empty>Decisions are for Hub admins.</Empty>;

  const groups = [...new Map(items.map((i) => [i.group, items.filter((x) => x.group === i.group).length])).entries()];
  const shown = items.filter((i) => (!group || i.group === group) && (!market || (market === "GRP" ? !i.market_id : i.market_id === market)));
  const name = (id: string | null) => (id ? markets.find((m) => m.id === id)?.name ?? "?" : "Group");
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

  async function act(i: Decision, decision: "accept" | "keep") {
    if (!i.inline) return;
    setErr(null); setBusy(i.key);
    const r = await fetch(i.inline.api, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ run_id: i.inline.run_id, finding_id: i.inline.finding_id, decision }) });
    const j = await r.json().catch(() => ({}));
    setBusy(null);
    if (!r.ok) { setErr(`${i.title}: ${j.error ?? `Error ${r.status}`}`); return; }
    setDone({ ...done, [i.key]: decision === "accept" ? (j.result ?? "done") : i.inline.keep.toLowerCase() });
    invalidate("decisions", "obligation_verifications", "fee_verifications", "issues", "compliance_events", "obligations", "actions", "register_counts", "contacts", "firms");
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Decisions</h1>
        <p className="max-w-3xl text-sm text-gray-500">Everything the Hub&rsquo;s checks have found that needs a person to accept or set aside, from every page, most urgent first. Nothing changes until you decide.</p>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <button onClick={() => setGroup("")} className={!group ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>All ({items.length})</button>
        {groups.map(([g, n]) => <button key={g} onClick={() => setGroup(g)} className={group === g ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>{g} ({n})</button>)}
        <select value={market} onChange={(e) => setMarket(e.target.value)} className="input ml-auto w-auto py-0.5 text-[11px]">
          <option value="">All markets</option><option value="GRP">Group-wide</option>
          {markets.filter((m) => items.some((i) => i.market_id === m.id)).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
      </div>
      {err && <p className="text-sm text-red-600">{err}</p>}
      {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : !shown.length ? <Empty>Nothing waiting for a decision.</Empty> : (
        <ul className="divide-y divide-gray-100 rounded-lg border border-gray-200 bg-white">
          {shown.map((i) => {
            const late = i.due && i.due < today;
            return (
              <li key={i.key} className={`flex flex-wrap items-start gap-3 px-3 py-2 ${done[i.key] ? "opacity-50" : ""}`}>
                <div className="min-w-0 flex-1">
                  <div className="text-[10px] uppercase tracking-wide text-gray-500">{i.group} · {name(i.market_id)}
                    {i.type === "urgent" && i.rank === 0 && <span className="ml-1 rounded bg-red-100 px-1 font-semibold text-red-800">critical</span>}
                    {i.due && <span className={`ml-1 ${late ? "font-semibold text-red-600" : ""}`}>· {late ? "was due" : "due"} {format(parseISO(i.due), "d MMM yyyy")}</span>}</div>
                  <div className="text-sm font-medium">{i.title}</div>
                  {i.detail && <div className="line-clamp-2 text-xs text-gray-600" title={i.detail}>{i.detail}</div>}
                </div>
                <div className="flex shrink-0 items-center gap-1 pt-3">
                  {done[i.key] ? <span className="text-[11px] text-emerald-700">✓ {done[i.key]}</span> : <>
                    {i.inline && <>
                      <button disabled={busy === i.key} onClick={() => act(i, "accept")} className="btn-primary py-0 text-[11px]">{i.inline.accept}</button>
                      <button disabled={busy === i.key} onClick={() => act(i, "keep")} className="btn-ghost py-0 text-[11px]">{i.inline.keep}</button>
                    </>}
                    <Link href={i.href} className="px-1 text-[11px] text-brand-700 underline">{i.inline ? "details" : "Review"}</Link>
                  </>}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
