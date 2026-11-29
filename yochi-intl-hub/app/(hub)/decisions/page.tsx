"use client";

// One queue for every decision the Hub's checks are waiting on, most urgent first.
import Link from "next/link";
import { useState } from "react";
import { format, parseISO } from "date-fns";
import { useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { useDecisions, type Decision } from "@/lib/decisions";
import { Empty } from "@/components/ui";
import { FoldedFindings } from "@/components/FoldedFindings";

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
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [confirm, setConfirm] = useState<"accept" | "keep" | null>(null);
  const [progress, setProgress] = useState<string | null>(null);
  if (me && !admin) return <Empty>Decisions are for Hub admins.</Empty>;

  const groups = [...new Map(items.map((i) => [i.group, items.filter((x) => x.group === i.group).length])).entries()];
  const shown = items.filter((i) => (!group || i.group === group) && (!market || (market === "GRP" ? !i.market_id : i.market_id === market)));
  const name = (id: string | null) => (id ? markets.find((m) => m.id === id)?.name ?? "?" : "Group");
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

  async function send(i: Decision, decision: "accept" | "keep"): Promise<string | null> {
    if (!i.inline) return null;
    const r = await fetch(i.inline.api, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ run_id: i.inline.run_id, finding_id: i.inline.finding_id, decision }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { setErr(`${i.title}: ${j.error ?? `Error ${r.status}`}`); return null; }
    return decision === "accept" ? (j.result ?? "done") : i.inline.keep.toLowerCase();
  }
  async function bulk(decision: "accept" | "keep") {
    setConfirm(null); setErr(null);
    const list = shown.filter((i) => picked.has(i.key) && i.inline && !done[i.key]);
    const results: Record<string, string> = {};
    for (const [n, i] of list.entries()) {
      setProgress(`${n + 1} of ${list.length}…`);
      const res = await send(i, decision);   // one at a time: each goes through the same checks as a single click
      if (res) results[i.key] = res;
    }
    setDone((d) => ({ ...d, ...results }));
    setPicked(new Set()); setProgress(null);
    invalidate("decisions", "obligation_verifications", "fee_verifications", "issues", "compliance_events", "obligations", "actions", "register_counts", "contacts", "firms");
  }
  async function act(i: Decision, decision: "accept" | "keep") {
    setErr(null); setBusy(i.key);
    const res = await send(i, decision);
    setBusy(null);
    if (!res) return;
    setDone({ ...done, [i.key]: res });
    invalidate("decisions", "obligation_verifications", "fee_verifications", "issues", "compliance_events", "obligations", "actions", "register_counts", "contacts", "firms");
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold">Decisions</h1>
        <p className="max-w-3xl text-sm text-gray-500">Everything the Hub&rsquo;s checks have found that needs a person to accept or set aside, from every page, most urgent first. Nothing changes until you decide.</p>
        {admin && <Link href="/decisions/review" className="btn-primary mt-2 inline-block">Review one at a time (keyboard)</Link>}
      </div>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <button onClick={() => setGroup("")} className={!group ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>All ({items.length})</button>
        {groups.map(([g, n]) => <button key={g} onClick={() => setGroup(g)} className={group === g ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>{g} ({n})</button>)}
        <select value={market} onChange={(e) => setMarket(e.target.value)} className="input ml-auto w-auto py-0.5 text-[11px]">
          <option value="">All markets</option><option value="GRP">Group-wide</option>
          {markets.filter((m) => items.some((i) => i.market_id === m.id)).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
      </div>
      {admin && (group === "" || group === "From documents") && <FoldedFindings />}
      {err && <p className="text-sm text-red-600">{err}</p>}
      {(() => {
        const selectable = shown.filter((i) => i.inline && !done[i.key]);
        const n = selectable.filter((i) => picked.has(i.key)).length;
        if (!selectable.length) return null;
        return (
          <div className="flex flex-wrap items-center gap-2 rounded-lg bg-gray-50 px-3 py-1.5 text-xs">
            <label className="flex items-center gap-1"><input type="checkbox" checked={n === selectable.length && n > 0}
              onChange={(e) => setPicked(e.target.checked ? new Set(selectable.map((i) => i.key)) : new Set())} /> Select all shown ({selectable.length})</label>
            {!confirm && !progress && (() => {
              // the Hub's clear-cut recommendations, selectable in one click (each still needs Accept / Dismiss and a confirm)
              const yes = selectable.filter((i) => i.rec?.confidence === "high" && i.rec.action === "accept");
              const no = selectable.filter((i) => i.rec?.confidence === "high" && i.rec.action === "keep");
              return <>
                {yes.length > 0 && <button onClick={() => setPicked(new Set(yes.map((i) => i.key)))} className="btn-ghost py-0 text-[11px]">Select {yes.length} the Hub would accept</button>}
                {no.length > 0 && <button onClick={() => setPicked(new Set(no.map((i) => i.key)))} className="btn-ghost py-0 text-[11px]">Select {no.length} the Hub would set aside</button>}
              </>;
            })()}
            {n > 0 && !confirm && !progress && <>
              <span className="text-gray-500">{n} selected</span>
              <button onClick={() => setConfirm("accept")} className="btn-primary py-0 text-[11px]">Accept selected</button>
              <button onClick={() => setConfirm("keep")} className="btn-ghost py-0 text-[11px]">Dismiss / keep selected</button>
            </>}
            {confirm && <span className="flex items-center gap-2 rounded bg-amber-50 px-2 py-0.5 text-amber-900">
              {confirm === "accept" ? `Accept ${n}? Each applies its own action (raise an issue, re-date the calendar, add or retire an obligation, update a fee, approve a contact).` : `Dismiss or keep the Hub's value for ${n}?`}
              <button onClick={() => bulk(confirm)} className="btn-primary py-0 text-[11px]">Yes, {confirm === "accept" ? "accept" : "dismiss"} {n}</button>
              <button onClick={() => setConfirm(null)} className="btn-ghost py-0 text-[11px]">Cancel</button>
            </span>}
            {progress && <span className="text-brand-700">Working: {progress}</span>}
          </div>
        );
      })()}
      {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : !shown.length ? <Empty>Nothing waiting for a decision.</Empty> : (
        <ul className="divide-y divide-gray-100 rounded-lg border border-gray-200 bg-white">
          {shown.map((i) => {
            const late = i.due && i.due < today;
            return (
              <li key={i.key} className={`flex flex-wrap items-start gap-3 px-3 py-2 ${done[i.key] ? "opacity-50" : ""}`}>
                <input type="checkbox" className="mt-1" disabled={!i.inline || !!done[i.key]} checked={picked.has(i.key)} aria-label="Select"
                  onChange={(e) => { const p = new Set(picked); if (e.target.checked) p.add(i.key); else p.delete(i.key); setPicked(p); }} />
                <div className="min-w-0 flex-1 basis-[calc(100%-2.5rem)] sm:basis-0">
                  <div className="text-[10px] uppercase tracking-wide text-gray-500">{i.group} · {name(i.market_id)}
                    {i.type === "urgent" && i.rank === 0 && <span className="ml-1 rounded bg-red-100 px-1 font-semibold text-red-800">critical</span>}
                    {i.due && <span className={`ml-1 ${late ? "font-semibold text-red-600" : ""}`}>· {late ? "was due" : "due"} {format(parseISO(i.due), "d MMM yyyy")}</span>}</div>
                  <div className="text-sm font-medium">{i.title}</div>
                  {i.detail && <div className="line-clamp-2 text-xs text-gray-600" title={i.detail}>{i.detail}</div>}
                  {i.rec && !done[i.key] && (
                    <div className={`mt-0.5 text-[11px] ${i.rec.action === "accept" ? "text-emerald-800" : "text-gray-600"}`}>
                      <b>Hub suggests {i.rec.action === "accept" ? (i.inline?.accept ?? "accept").toLowerCase() : (i.inline?.keep ?? "set aside").toLowerCase()}</b>
                      {i.rec.confidence !== "high" && <span className="text-gray-500"> ({i.rec.confidence} confidence)</span>}: {i.rec.reason}
                    </div>
                  )}
                </div>
                <div className="ml-7 flex shrink-0 flex-wrap items-center gap-1 sm:ml-0 sm:pt-3">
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
