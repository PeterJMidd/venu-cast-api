"use client";

// Review mode: work the Decisions queue one item at a time, most urgent first, with the full detail and the Hub's
// recommendation. Keys: A = accept, S = set aside, → or J = skip, ← or K = back. Each decision goes through the same
// checks as a click on the Decisions page; nothing is decided by moving past an item.
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { format, parseISO } from "date-fns";
import { useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { useDecisions, type Decision } from "@/lib/decisions";
import { Empty } from "@/components/ui";

export default function ReviewPage() {
  const { data: me } = useMe();
  const admin = me?.role === "admin";
  const { data: live = [], isLoading } = useDecisions(admin);
  // the queue is frozen for the session (a background refresh must not move the item on screen)
  const [snap, setSnap] = useState<Decision[] | null>(null);
  useEffect(() => { if (!snap && live.length) setSnap(live); }, [live, snap]);
  const items = snap ?? live;
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [group, setGroup] = useState("");
  const [market, setMarket] = useState("");
  const [onlyRec, setOnlyRec] = useState(false);
  const [done, setDone] = useState<Record<string, string>>({});
  const [acceptedKeys, setAcceptedKeys] = useState<Set<string>>(new Set());
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  const [pos, setPos] = useState(0);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const started = useRef(Date.now());

  // decided items stay in place (marked) so the position doesn't jump
  const queue = useMemo(() => items.filter((i) => i.inline && (!group || i.group === group)
    && (!market || (market === "GRP" ? !i.market_id : i.market_id === market)) && (!onlyRec || !!i.rec)), [items, group, market, onlyRec]);
  const open = queue.filter((i) => !done[i.key]);
  const cur: Decision | undefined = queue[Math.min(pos, Math.max(0, queue.length - 1))];
  const name = (id: string | null) => (id ? markets.find((m) => m.id === id)?.name ?? "?" : "Group-wide");
  const groups = [...new Map(items.filter((i) => i.inline).map((i) => [i.group, items.filter((x) => x.inline && x.group === i.group).length])).entries()];
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });

  const next = useCallback(() => {
    // move to the next item not yet decided (wrapping once to pick up skipped ones)
    for (let k = 1; k <= queue.length; k++) {
      const i = (pos + k) % queue.length;
      if (!done[queue[i].key]) { setPos(i); return; }
    }
  }, [queue, pos, done]);

  const decide = useCallback(async (decision: "accept" | "keep") => {
    if (!cur?.inline || busy || done[cur.key]) return;
    setBusy(true); setErr(null);
    const r = await fetch(cur.inline.api, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ run_id: cur.inline.run_id, finding_id: cur.inline.finding_id, decision }) });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    if (!r.ok) { setErr(j.error ?? `Error ${r.status}`); return; }
    setDone((d) => ({ ...d, [cur.key]: decision === "accept" ? (j.result ?? cur.inline!.accept) : cur.inline!.keep }));
    if (decision === "accept") setAcceptedKeys((s) => new Set(s).add(cur.key));
    next();
  }, [cur, busy, done, next]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(t.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "a") { e.preventDefault(); decide("accept"); }
      else if (k === "s") { e.preventDefault(); decide("keep"); }
      else if (k === "arrowright" || k === "j") { e.preventDefault(); if (cur) setSkipped((s) => new Set(s).add(cur.key)); next(); }
      else if (k === "arrowleft" || k === "k") { e.preventDefault(); setPos((p) => Math.max(0, p - 1)); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [decide, next, cur]);

  // when leaving, refresh everything the decisions touched
  useEffect(() => () => { invalidate("decisions", "obligation_verifications", "fee_verifications", "issues", "obligations", "actions", "contacts", "source_reviews"); }, [invalidate]);

  if (me && !admin) return <Empty>Decisions are for Hub admins.</Empty>;
  const n = Object.keys(done).length;
  const mins = Math.max(1, Math.round((Date.now() - started.current) / 60000));
  const accepted = acceptedKeys.size;

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Review decisions</h1>
          <p className="text-sm text-gray-600">One at a time, most urgent first. <b>A</b> accept · <b>S</b> set aside · <b>→</b> skip · <b>←</b> back.</p>
        </div>
        <Link href="/decisions" className="btn-ghost">Back to the list</Link>
      </div>
      <div className="card flex flex-wrap items-center gap-2 p-3 text-xs">
        <select value={group} onChange={(e) => { setGroup(e.target.value); setPos(0); }} className="input w-auto py-0.5 text-xs">
          <option value="">Every kind ({items.filter((i) => i.inline).length})</option>
          {groups.map(([g, c]) => <option key={g} value={g}>{g} ({c})</option>)}
        </select>
        <select value={market} onChange={(e) => { setMarket(e.target.value); setPos(0); }} className="input w-auto py-0.5 text-xs">
          <option value="">All markets</option><option value="GRP">Group-wide</option>
          {markets.filter((m) => items.some((i) => i.market_id === m.id)).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
        <label className="flex items-center gap-1"><input type="checkbox" checked={onlyRec} onChange={(e) => { setOnlyRec(e.target.checked); setPos(0); }} /> Only items with a Hub recommendation</label>
        <span className="ml-auto text-gray-600">
          {n ? `This session: ${n} decided (${accepted} accepted) in ${mins} min · ` : ""}{open.length} left{skipped.size ? ` · ${skipped.size} skipped` : ""}
        </span>
      </div>

      {isLoading ? <p className="text-sm text-gray-500">Loading…</p> : !cur || !open.length ? (
        <Empty>{n ? `All done here: ${n} decided this session.` : "Nothing waiting for a decision here."}</Empty>
      ) : (
        <div className="card space-y-3 p-4">
          <div className="flex flex-wrap items-baseline gap-2 text-[11px] uppercase tracking-wide text-gray-500">
            <span>{cur.group} · {name(cur.market_id)}</span>
            {cur.due && <span className={cur.due < today ? "font-semibold text-red-600" : ""}>· {cur.due < today ? "was due" : "due"} {format(parseISO(cur.due), "d MMM yyyy")}</span>}
            <span className="ml-auto normal-case tracking-normal">{Math.min(pos, queue.length - 1) + 1} of {queue.length}</span>
          </div>
          <h2 className="text-lg font-semibold">{cur.title}</h2>
          {cur.detail && <p className="whitespace-pre-wrap text-sm text-gray-700">{cur.detail}</p>}
          {cur.rec && (
            <p className={`rounded border px-3 py-2 text-sm ${cur.rec.action === "accept" ? "border-emerald-200 bg-emerald-50 text-emerald-900" : "border-gray-200 bg-gray-50 text-gray-800"}`}>
              <b>Hub suggests: {cur.rec.action === "accept" ? cur.inline!.accept : cur.inline!.keep}</b> ({cur.rec.confidence} confidence). {cur.rec.reason}
            </p>
          )}
          {done[cur.key] ? (
            <p className="text-sm text-emerald-700">✓ {done[cur.key]}</p>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <button disabled={busy} onClick={() => decide("accept")} className="btn-primary">{cur.inline!.accept} <kbd className="ml-1 rounded bg-white/20 px-1 text-[10px]">A</kbd></button>
              <button disabled={busy} onClick={() => decide("keep")} className="btn-ghost">{cur.inline!.keep} <kbd className="ml-1 rounded bg-gray-100 px-1 text-[10px]">S</kbd></button>
              <button disabled={busy} onClick={() => { setSkipped((s) => new Set(s).add(cur.key)); next(); }} className="btn-ghost">Skip <kbd className="ml-1 rounded bg-gray-100 px-1 text-[10px]">→</kbd></button>
              <Link href={cur.href} target="_blank" className="ml-auto text-xs text-brand-700 underline">Open the source page</Link>
            </div>
          )}
          {busy && <p className="text-xs text-gray-500">Working…</p>}
          {err && <p className="text-sm text-red-600">{err}</p>}
        </div>
      )}
    </div>
  );
}
